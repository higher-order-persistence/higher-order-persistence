#include "data/random_graph_models.hpp"
#include "utils/aggregation.hpp"
#include "utils/diagrams.hpp"
#include "utils/persistence.hpp"
#include "utils/timing.hpp"
#include "utils/wasserstein.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace vpd;

namespace {

constexpr int kSamplesPerModel = 30;
constexpr uint64_t kBaseSeed = 14ULL;

struct Options {
    std::string root = ".";
    bool force = false;
    bool dry_run = false;
    bool skip_wasserstein = false;
    double min_persistence = 0.0;
};

struct Paths {
    fs::path raw_root;
    fs::path graphs;
    fs::path diagrams;
    fs::path vpds;
    fs::path aggregations;
    fs::path wasserstein;
    fs::path timings;
};

struct PairSummaryRow {
    std::string left_model;
    std::string right_model;
    double naive_norm{};
    double certified_norm{};
};

std::string sanitize_name(std::string name) {
    for (char& c : name) {
        if (c == ' ' || c == '/' || c == '\\' || c == ':' || c == ';' || c == ',') {
            c = '_';
        }
    }
    return name;
}

std::string persistence_tag(double min_persistence) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6) << min_persistence;

    std::string tag = ss.str();

    for (char& c : tag) {
        if (c == '.') {
            c = 'p';
        }
    }

    return tag;
}

Options parse_options(int argc, char** argv) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--force") {
            options.force = true;
        } else if (arg == "--dry-run") {
            options.dry_run = true;
        } else if (arg == "--skip-wasserstein") {
            options.skip_wasserstein = true;
        } else if (arg == "--root") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--root requires a path argument.");
            }

            options.root = argv[++i];
        } else if (arg == "--min-persistence") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--min-persistence requires a numeric argument.");
            }

            options.min_persistence = std::stod(argv[++i]);

            if (!std::isfinite(options.min_persistence) || options.min_persistence < 0.0) {
                throw std::invalid_argument("--min-persistence must be finite and nonnegative.");
            }
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    return options;
}

Paths make_paths(const Options& options) {
    Paths paths;
    paths.raw_root = fs::path(options.root) / "results" / "raw" / "Runtime_on_Random_Graphs";

    if (options.skip_wasserstein) {
        paths.raw_root /= "aggregation_only";
    }

    if (options.min_persistence > 0.0) {
        paths.raw_root /= "min_persistence_" + persistence_tag(options.min_persistence);
    }

    paths.graphs = paths.raw_root / "graphs";
    paths.diagrams = paths.raw_root / "diagrams";
    paths.vpds = paths.raw_root / "vpds";
    paths.aggregations = paths.raw_root / "aggregations";
    paths.wasserstein = paths.raw_root / "wasserstein";
    paths.timings = paths.raw_root / "timings";
    return paths;
}

void ensure_directories(const Paths& paths, const Options& options) {
    fs::create_directories(paths.graphs);
    fs::create_directories(paths.diagrams);
    fs::create_directories(paths.vpds);
    fs::create_directories(paths.aggregations);
    fs::create_directories(paths.timings);

    if (!options.skip_wasserstein) {
        fs::create_directories(paths.wasserstein);
    }
}

bool cache_exists(const fs::path& path, const Options& options) {
    return !options.force && fs::exists(path);
}

std::ofstream open_write(const fs::path& path, std::ios::openmode mode = std::ios::out) {
    fs::create_directories(path.parent_path());

    std::ofstream file(path, mode);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open file for writing: " + path.string());
    }

    file << std::setprecision(17);
    return file;
}

std::ifstream open_read(const fs::path& path) {
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open file for reading: " + path.string());
    }

    return file;
}

uint64_t deterministic_seed(int model_index, int sample_index) {
    return kBaseSeed +
           1000003ULL * static_cast<uint64_t>(model_index + 1) +
           9176ULL * static_cast<uint64_t>(sample_index + 1);
}

void append_timing(
    const Paths& paths,
    const std::string& stage,
    const std::string& unit,
    double seconds
) {
    const fs::path path = paths.timings / "runtime_timings.csv";
    const bool exists = fs::exists(path);

    std::ofstream file = open_write(path, std::ios::app);

    if (!exists) {
        file << "stage,unit,seconds\n";
    }

    file << stage << "," << unit << "," << seconds << "\n";
}

void reset_run_level_outputs_if_forced(const Paths& paths, const Options& options) {
    if (!options.force) {
        return;
    }

    fs::remove(paths.timings / "runtime_timings.csv");
    fs::remove(paths.raw_root / "pair_summary.csv");
}

void write_graph_cache(const Graph& graph, const fs::path& path) {
    std::ofstream file = open_write(path);
    file << "u,v,step,time\n";

    for (const Edge& edge : graph.get_edges()) {
        file << edge.u << "," << edge.v << "," << edge.step << "," << edge.time << "\n";
    }
}

Graph read_graph_cache(const fs::path& path, int vertex_count) {
    std::ifstream file = open_read(path);

    std::string line;
    std::getline(file, line);

    Graph graph(vertex_count);

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        std::stringstream ss(line);
        std::string token;

        std::getline(ss, token, ',');
        const int u = std::stoi(token);

        std::getline(ss, token, ',');
        const int v = std::stoi(token);

        std::getline(ss, token, ',');
        const int step = std::stoi(token);

        std::getline(ss, token, ',');
        const double time = std::stod(token);

        graph.add_edge(u, v, step, time);
    }

    return graph;
}

void write_pd1_cache(const VPD1& diagram, const fs::path& path) {
    std::ofstream file = open_write(path);
    file << "birth,death,coefficient\n";

    for (const auto& [atom, coefficient] : diagram) {
        file << atom.birth << "," << atom.death << "," << coefficient << "\n";
    }
}

VPD1 read_pd1_cache(const fs::path& path) {
    std::ifstream file = open_read(path);

    std::string line;
    std::getline(file, line);

    VPD1 diagram;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        std::stringstream ss(line);
        std::string token;

        std::getline(ss, token, ',');
        const double birth = std::stod(token);

        std::getline(ss, token, ',');
        const double death = std::stod(token);

        std::getline(ss, token, ',');
        const double coefficient = std::stod(token);

        add_to_diagram(diagram, Atom1(birth, death), coefficient);
    }

    clean_diagram(diagram);
    return diagram;
}

void write_vpd2_cache(const VPD2& diagram, const fs::path& path) {
    std::ofstream file = open_write(path);
    file << "left_birth,left_death,right_birth,right_death,coefficient\n";

    for (const auto& [atom, coefficient] : diagram) {
        file << atom.left.birth << ","
             << atom.left.death << ","
             << atom.right.birth << ","
             << atom.right.death << ","
             << coefficient << "\n";
    }
}

VPD2 read_vpd2_cache(const fs::path& path) {
    std::ifstream file = open_read(path);

    std::string line;
    std::getline(file, line);

    VPD2 diagram;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        std::stringstream ss(line);
        std::string token;

        std::getline(ss, token, ',');
        const double left_birth = std::stod(token);

        std::getline(ss, token, ',');
        const double left_death = std::stod(token);

        std::getline(ss, token, ',');
        const double right_birth = std::stod(token);

        std::getline(ss, token, ',');
        const double right_death = std::stod(token);

        std::getline(ss, token, ',');
        const double coefficient = std::stod(token);

        add_to_diagram(
            diagram,
            Atom2(Atom1(left_birth, left_death), Atom1(right_birth, right_death)),
            coefficient
        );
    }

    clean_diagram(diagram);
    return diagram;
}

void write_scalar_cache(double value, const fs::path& path, const std::string& name) {
    std::ofstream file = open_write(path);
    file << name << "\n";
    file << value << "\n";
}

double read_scalar_cache(const fs::path& path) {
    std::ifstream file = open_read(path);

    std::string header;
    std::string value;

    std::getline(file, header);
    std::getline(file, value);

    if (value.empty()) {
        throw std::runtime_error("Scalar cache is malformed: " + path.string());
    }

    return std::stod(value);
}

fs::path graph_path(const Paths& paths, const std::string& model, int sample) {
    return paths.graphs / (model + "_sample_" + std::to_string(sample) + ".csv");
}

fs::path diagram_path(const Paths& paths, const std::string& model, int sample) {
    return paths.diagrams / (model + "_sample_" + std::to_string(sample) + "_pd1.csv");
}

fs::path vpd_path(const Paths& paths, const std::string& left, const std::string& right, int sample) {
    return paths.vpds / (left + "__vs__" + right + "_sample_" + std::to_string(sample) + "_vpd1.csv");
}

fs::path aggregation_path(const Paths& paths, const std::string& left, const std::string& right) {
    return paths.aggregations / (left + "__vs__" + right + "_mean_A1_vpd2.csv");
}

fs::path harmonic_path(const Paths& paths, const std::string& left, const std::string& right) {
    return paths.aggregations / (left + "__vs__" + right + "_harmonic_character.csv");
}

fs::path wasserstein_path(
    const Paths& paths,
    const std::string& left,
    const std::string& right,
    const std::string& method
) {
    return paths.wasserstein / (left + "__vs__" + right + "_W1_VPD2_to_zero_" + method + ".csv");
}

Graph generate_or_load_graph(
    const Paths& paths,
    int model_index,
    const std::string& model_name,
    const GraphGenerator& generator,
    int sample,
    const Options& options
) {
    const fs::path path = graph_path(paths, model_name, sample);

    if (cache_exists(path, options)) {
        return read_graph_cache(path, kRandomGraphVertexCount);
    }

    Timer timer;
    timer.start();

    Graph graph = generator(deterministic_seed(model_index, sample));

    const double seconds = timer.stop_seconds();

    write_graph_cache(graph, path);
    append_timing(paths, "generate_graph", model_name + "_sample_" + std::to_string(sample), seconds);

    return graph;
}

VPD1 compute_or_load_diagram(
    const Paths& paths,
    const std::string& model_name,
    int sample,
    const Graph& graph,
    const Options& options
) {
    const fs::path path = diagram_path(paths, model_name, sample);

    if (cache_exists(path, options)) {
        return read_pd1_cache(path);
    }

    Timer timer;
    timer.start();

    VPD1 diagram = compute_H1_persistence(graph);
    diagram = prune_low_persistence(diagram, options.min_persistence);

    const double seconds = timer.stop_seconds();

    write_pd1_cache(diagram, path);
    append_timing(paths, "compute_persistence", model_name + "_sample_" + std::to_string(sample), seconds);

    return diagram;
}

VPD1 compute_or_load_vpd(
    const Paths& paths,
    const std::string& left_name,
    const std::string& right_name,
    int sample,
    const VPD1& left,
    const VPD1& right,
    const Options& options
) {
    const fs::path path = vpd_path(paths, left_name, right_name, sample);

    if (cache_exists(path, options)) {
        return read_pd1_cache(path);
    }

    VPD1 vpd = subtract_diagrams(left, right);
    write_pd1_cache(vpd, path);

    return vpd;
}

VPD2 compute_or_load_explicit_aggregation(
    const Paths& paths,
    const std::string& left_name,
    const std::string& right_name,
    const std::vector<VPD1>& vpds,
    const Options& options
) {
    const fs::path path = aggregation_path(paths, left_name, right_name);

    if (cache_exists(path, options)) {
        return read_vpd2_cache(path);
    }

    Timer timer;
    timer.start();

    VPD2 aggregate = mean_A1_explicit(vpds);

    const double seconds = timer.stop_seconds();

    write_vpd2_cache(aggregate, path);
    append_timing(paths, "aggregation_explicit_mean_A1", left_name + "__vs__" + right_name, seconds);

    return aggregate;
}

void compute_or_load_harmonic_aggregation(
    const Paths& paths,
    const std::string& left_name,
    const std::string& right_name,
    const std::vector<VPD1>& vpds,
    const Options& options
) {
    const fs::path path = harmonic_path(paths, left_name, right_name);

    if (cache_exists(path, options)) {
        return;
    }

    Timer timer;
    timer.start();

    const std::complex<double> value = mean_A1_harmonic_zeta(vpds, default_phase_atom1);

    const double seconds = timer.stop_seconds();

    std::ofstream file = open_write(path);
    file << "real,imag\n";
    file << value.real() << "," << value.imag() << "\n";

    append_timing(paths, "aggregation_harmonic_mean_A1", left_name + "__vs__" + right_name, seconds);
}

double compute_or_load_wasserstein_naive(
    const Paths& paths,
    const std::string& left_name,
    const std::string& right_name,
    const VPD2& aggregate,
    const Options& options
) {
    const fs::path path = wasserstein_path(paths, left_name, right_name, "naive");

    if (cache_exists(path, options)) {
        return read_scalar_cache(path);
    }

    Timer timer;
    timer.start();

    const double value = W1_VPD2_to_zero_naive(aggregate);

    const double seconds = timer.stop_seconds();

    write_scalar_cache(value, path, "wasserstein_norm");
    append_timing(paths, "wasserstein_naive_W1_VPD2_to_zero", left_name + "__vs__" + right_name, seconds);

    return value;
}

double compute_or_load_wasserstein_certified(
    const Paths& paths,
    const std::string& left_name,
    const std::string& right_name,
    const VPD2& aggregate,
    const Options& options
) {
    const fs::path path = wasserstein_path(paths, left_name, right_name, "certified");

    if (cache_exists(path, options)) {
        return read_scalar_cache(path);
    }

    Timer timer;
    timer.start();

    WassersteinMemo memo;
    const double value = W1_VPD2_to_zero_certified(aggregate, memo);

    const double seconds = timer.stop_seconds();

    write_scalar_cache(value, path, "wasserstein_norm");
    append_timing(paths, "wasserstein_certified_W1_VPD2_to_zero", left_name + "__vs__" + right_name, seconds);

    return value;
}

void write_pair_summary(const Paths& paths, const std::vector<PairSummaryRow>& rows) {
    const fs::path path = paths.raw_root / "pair_summary.csv";
    std::ofstream file = open_write(path);

    file << "left_model,right_model,naive_norm,certified_norm,absolute_difference\n";

    for (const PairSummaryRow& row : rows) {
        file << row.left_model << ","
             << row.right_model << ","
             << row.naive_norm << ","
             << row.certified_norm << ","
             << std::abs(row.naive_norm - row.certified_norm) << "\n";
    }
}

void run_pipeline(const Options& options) {
    const Paths paths = make_paths(options);
    ensure_directories(paths, options);
    reset_run_level_outputs_if_forced(paths, options);

    const auto generators = all_random_graph_models();
    const int model_count = static_cast<int>(generators.size());

    if (options.dry_run) {
        std::cout << "Dry run: " << model_count << " models, "
                  << kSamplesPerModel << " samples per model, seed base "
                  << kBaseSeed << ", min persistence "
                  << options.min_persistence << ", skip Wasserstein "
                  << (options.skip_wasserstein ? "true" : "false") << ".\n";
        return;
    }

    std::vector<std::string> model_names;
    std::vector<std::vector<VPD1>> diagrams(model_count);

    for (int model_index = 0; model_index < model_count; ++model_index) {
        const std::string model_name = sanitize_name(generators[model_index].first);

        model_names.push_back(model_name);
        diagrams[model_index].resize(kSamplesPerModel);

        for (int sample = 0; sample < kSamplesPerModel; ++sample) {
            Graph graph = generate_or_load_graph(
                paths,
                model_index,
                model_name,
                generators[model_index].second,
                sample,
                options
            );

            diagrams[model_index][sample] = compute_or_load_diagram(
                paths,
                model_name,
                sample,
                graph,
                options
            );
        }
    }

    std::vector<PairSummaryRow> pair_summary_rows;

    for (int left_index = 0; left_index < model_count; ++left_index) {
        for (int right_index = left_index + 1; right_index < model_count; ++right_index) {
            const std::string& left_name = model_names[left_index];
            const std::string& right_name = model_names[right_index];

            std::vector<VPD1> pair_vpds;
            pair_vpds.reserve(kSamplesPerModel);

            for (int sample = 0; sample < kSamplesPerModel; ++sample) {
                pair_vpds.push_back(
                    compute_or_load_vpd(
                        paths,
                        left_name,
                        right_name,
                        sample,
                        diagrams[left_index][sample],
                        diagrams[right_index][sample],
                        options
                    )
                );
            }

            VPD2 aggregate = compute_or_load_explicit_aggregation(
                paths,
                left_name,
                right_name,
                pair_vpds,
                options
            );

            compute_or_load_harmonic_aggregation(
                paths,
                left_name,
                right_name,
                pair_vpds,
                options
            );

            if (options.skip_wasserstein) {
                std::cout << left_name << " vs " << right_name
                          << ": aggregation complete"
                          << "\n";
                continue;
            }

            const double naive_norm = compute_or_load_wasserstein_naive(
                paths,
                left_name,
                right_name,
                aggregate,
                options
            );

            const double certified_norm = compute_or_load_wasserstein_certified(
                paths,
                left_name,
                right_name,
                aggregate,
                options
            );

            pair_summary_rows.push_back(
                PairSummaryRow{left_name, right_name, naive_norm, certified_norm}
            );

            std::cout << left_name << " vs " << right_name
                      << ": naive=" << naive_norm
                      << ", certified=" << certified_norm
                      << ", diff=" << std::abs(naive_norm - certified_norm)
                      << "\n";
        }
    }

    if (!options.skip_wasserstein) {
        write_pair_summary(paths, pair_summary_rows);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        run_pipeline(options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }

    return 0;
}