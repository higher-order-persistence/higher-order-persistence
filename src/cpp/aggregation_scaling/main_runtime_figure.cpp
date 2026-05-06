#include "data/random_graph_models.hpp"
#include "utils/aggregation.hpp"
#include "utils/diagrams.hpp"
#include "utils/persistence.hpp"
#include "utils/timing.hpp"
#include "utils/wasserstein.hpp"

#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace vpd;

namespace {

constexpr int kMinN = 0;
constexpr int kMaxN = 30;
constexpr int kSamplesPerAggregate = 30;
constexpr int kRepeats = 30;
constexpr uint64_t kBaseSeed = 20260502ULL;

struct Options {
    std::string root = ".";
    bool force = false;
};

std::string sanitize_name(std::string name) {
    for (char& c : name) {
        if (c == ' ' || c == '/' || c == '\\' || c == ':' || c == ';' || c == ',') {
            c = '_';
        }
    }
    return name;
}

std::string sanitize_csv_field(std::string value) {
    for (char& c : value) {
        if (c == ',' || c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--force") {
            options.force = true;
        } else if (arg == "--root") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--root requires a path argument.");
            }
            options.root = argv[++i];
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    return options;
}

uint64_t deterministic_seed(int model_index, int n, int repeat, int sample) {
    return kBaseSeed
         + 1000003ULL * static_cast<uint64_t>(model_index + 1)
         + 9176ULL * static_cast<uint64_t>(n + 1)
         + 6361ULL * static_cast<uint64_t>(repeat + 1)
         + 101ULL * static_cast<uint64_t>(sample + 1);
}

std::ofstream open_output(const fs::path& path, bool force) {
    fs::create_directories(path.parent_path());

    if (force && fs::exists(path)) {
        fs::remove(path);
    }

    const bool exists = fs::exists(path);

    std::ofstream file(path, std::ios::app);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open output file: " + path.string());
    }

    file << std::setprecision(17);

    if (!exists || force) {
        file << "model_index,model,n,repeat,m,algorithm,"
             << "success,error,"
             << "graph_generation_seconds,"
             << "persistence_seconds,"
             << "aggregation_seconds,"
             << "wasserstein_seconds,"
             << "total_seconds,"
             << "wasserstein_norm,"
             << "harmonic_real,"
             << "harmonic_imag\n";
    }

    return file;
}

void write_row(
    std::ofstream& out,
    int model_index,
    const std::string& model_name,
    int n,
    int repeat,
    const std::string& algorithm,
    bool success,
    const std::string& error,
    double graph_generation_seconds,
    double persistence_seconds,
    double aggregation_seconds,
    double wasserstein_seconds,
    double total_seconds,
    double wasserstein_norm,
    double harmonic_real,
    double harmonic_imag
) {
    out << model_index << ","
        << model_name << ","
        << n << ","
        << repeat << ","
        << kSamplesPerAggregate << ","
        << algorithm << ","
        << (success ? 1 : 0) << ","
        << sanitize_csv_field(error) << ","
        << graph_generation_seconds << ","
        << persistence_seconds << ","
        << aggregation_seconds << ","
        << wasserstein_seconds << ","
        << total_seconds << ","
        << wasserstein_norm << ","
        << harmonic_real << ","
        << harmonic_imag << "\n";

    out.flush();
}

void run_experiment(const Options& options) {
    const fs::path output_path =
        fs::path(options.root) /
        "results" /
        "raw" /
        "Runtime_on_Random_Graphs" /
        "figure_runtime_naive_vs_harmonic.csv";

    std::ofstream out = open_output(output_path, options.force);

    const auto models = all_sized_random_graph_models();

    for (int model_index = 0; model_index < static_cast<int>(models.size()); ++model_index) {
        const std::string model_name = sanitize_name(models[model_index].first);
        const SizedGraphGenerator& generator = models[model_index].second;

        for (int n = kMinN; n <= kMaxN; ++n) {
            for (int repeat = 0; repeat < kRepeats; ++repeat) {
                try {
                    std::vector<VPD1> diagrams;
                    diagrams.reserve(kSamplesPerAggregate);

                    Timer graph_timer;
                    graph_timer.start();

                    std::vector<Graph> graphs;
                    graphs.reserve(kSamplesPerAggregate);

                    for (int sample = 0; sample < kSamplesPerAggregate; ++sample) {
                        graphs.push_back(
                            generator(
                                n,
                                deterministic_seed(model_index, n, repeat, sample)
                            )
                        );
                    }

                    const double graph_generation_seconds = graph_timer.stop_seconds();

                    Timer persistence_timer;
                    persistence_timer.start();

                    for (const Graph& graph : graphs) {
                        diagrams.push_back(compute_H1_persistence(graph));
                    }

                    const double persistence_seconds = persistence_timer.stop_seconds();

                    double naive_aggregation_seconds = 0.0;
                    double naive_wasserstein_seconds = 0.0;
                    double naive_total_seconds = 0.0;
                    double naive_w1 = 0.0;
                    bool naive_success = true;
                    std::string naive_error;

                    try {
                        Timer naive_aggregation_timer;
                        naive_aggregation_timer.start();

                        const VPD2 explicit_mean = mean_A1_explicit(diagrams);

                        naive_aggregation_seconds = naive_aggregation_timer.stop_seconds();

                        Timer naive_wasserstein_timer;
                        naive_wasserstein_timer.start();

                        naive_w1 = W1_VPD2_to_zero_naive(explicit_mean);

                        naive_wasserstein_seconds = naive_wasserstein_timer.stop_seconds();

                        naive_total_seconds =
                            graph_generation_seconds +
                            persistence_seconds +
                            naive_aggregation_seconds +
                            naive_wasserstein_seconds;
                    } catch (const std::exception& error) {
                        naive_success = false;
                        naive_error = error.what();

                        naive_total_seconds =
                            graph_generation_seconds +
                            persistence_seconds +
                            naive_aggregation_seconds +
                            naive_wasserstein_seconds;
                    }

                    write_row(
                        out,
                        model_index,
                        model_name,
                        n,
                        repeat,
                        "naive",
                        naive_success,
                        naive_error,
                        graph_generation_seconds,
                        persistence_seconds,
                        naive_aggregation_seconds,
                        naive_wasserstein_seconds,
                        naive_total_seconds,
                        naive_w1,
                        0.0,
                        0.0
                    );

                    double harmonic_aggregation_seconds = 0.0;
                    double harmonic_total_seconds = 0.0;
                    double harmonic_real = 0.0;
                    double harmonic_imag = 0.0;
                    bool harmonic_success = true;
                    std::string harmonic_error;

                    try {
                        Timer harmonic_aggregation_timer;
                        harmonic_aggregation_timer.start();

                        const std::complex<double> harmonic =
                            mean_A1_harmonic_zeta(diagrams, default_phase_atom1);

                        harmonic_aggregation_seconds =
                            harmonic_aggregation_timer.stop_seconds();

                        harmonic_real = harmonic.real();
                        harmonic_imag = harmonic.imag();

                        harmonic_total_seconds =
                            graph_generation_seconds +
                            persistence_seconds +
                            harmonic_aggregation_seconds;
                    } catch (const std::exception& error) {
                        harmonic_success = false;
                        harmonic_error = error.what();

                        harmonic_total_seconds =
                            graph_generation_seconds +
                            persistence_seconds +
                            harmonic_aggregation_seconds;
                    }

                    write_row(
                        out,
                        model_index,
                        model_name,
                        n,
                        repeat,
                        "harmonic",
                        harmonic_success,
                        harmonic_error,
                        graph_generation_seconds,
                        persistence_seconds,
                        harmonic_aggregation_seconds,
                        0.0,
                        harmonic_total_seconds,
                        0.0,
                        harmonic_real,
                        harmonic_imag
                    );

                    std::cout << model_name
                              << " n=" << n
                              << " repeat=" << repeat
                              << " naive_success=" << (naive_success ? 1 : 0)
                              << " harmonic_success=" << (harmonic_success ? 1 : 0)
                              << " naive_total=" << naive_total_seconds
                              << " harmonic_total=" << harmonic_total_seconds
                              << "\n";
                } catch (const std::exception& error) {
                    const std::string run_error = error.what();

                    write_row(
                        out,
                        model_index,
                        model_name,
                        n,
                        repeat,
                        "naive",
                        false,
                        run_error,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0
                    );

                    write_row(
                        out,
                        model_index,
                        model_name,
                        n,
                        repeat,
                        "harmonic",
                        false,
                        run_error,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0
                    );

                    std::cout << model_name
                              << " n=" << n
                              << " repeat=" << repeat
                              << " failed: " << run_error
                              << "\n";
                }
            }
        }
    }

    std::cout << "Wrote results/raw/Runtime_on_Random_Graphs/figure_runtime_naive_vs_harmonic.csv\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        run_experiment(options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }

    return 0;
}