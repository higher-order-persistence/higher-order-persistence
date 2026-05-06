#include "data/graph.hpp"
#include "utils/aggregation.hpp"
#include "utils/diagrams.hpp"
#include "utils/persistence.hpp"
#include "utils/timing.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using namespace vpd;

namespace {

constexpr int kRuns = 30;
constexpr int kEpochs = 30;
constexpr double kWeightTolerance = 1.0e-15;
constexpr double kMinPersistence = 0.05;
constexpr double kSecondOrderCoefficientThreshold = 0.10;

struct Options {
    std::string root = ".";
    bool force = false;
};

struct MatrixShape {
    int rows{};
    int cols{};
};

struct WeightEntry {
    int row{};
    int col{};
    double value{};
};

using EpochWeights = std::map<std::string, std::vector<WeightEntry>>;
using RunEpochWeights = std::map<int, std::map<int, EpochWeights>>;

struct Architecture {
    int input_dim{};
    int hidden_dim{};
    int output_dim{};
    int input_offset{};
    int hidden1_offset{};
    int hidden2_offset{};
    int output_offset{};
    int vertex_count{};
};

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> tokens;
    std::string token;
    bool in_quotes = false;

    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];

        if (c == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                token.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (c == ',' && !in_quotes) {
            tokens.push_back(token);
            token.clear();
        } else {
            token.push_back(c);
        }
    }

    tokens.push_back(token);
    return tokens;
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

std::ifstream open_read(const fs::path& path) {
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open file for reading: " + path.string());
    }

    return file;
}

std::ofstream open_write(const fs::path& path) {
    fs::create_directories(path.parent_path());

    std::ofstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open file for writing: " + path.string());
    }

    file << std::setprecision(17);
    return file;
}

std::string csv_escape(const std::string& value) {
    bool needs_quotes = false;

    for (char c : value) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            needs_quotes = true;
            break;
        }
    }

    if (!needs_quotes) {
        return value;
    }

    std::string escaped = "\"";

    for (char c : value) {
        if (c == '"') {
            escaped += "\"\"";
        } else {
            escaped += c;
        }
    }

    escaped += "\"";
    return escaped;
}

std::string atom_expression(const HAtom& atom) {
    validate_atom(atom);

    if (atom.level == 1) {
        std::ostringstream ss;
        ss << std::setprecision(17)
           << "A(" << atom.base.birth << ";" << atom.base.death << ")";
        return ss.str();
    }

    if (!atom.left || !atom.right) {
        throw std::runtime_error("Higher-order HAtom is missing children.");
    }

    return "P(" + atom_expression(*atom.left) + ";" + atom_expression(*atom.right) + ")";
}

void skip_spaces(const std::string& text, std::size_t& pos) {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
}

void expect_char(const std::string& text, std::size_t& pos, char expected) {
    skip_spaces(text, pos);

    if (pos >= text.size() || text[pos] != expected) {
        throw std::runtime_error("Malformed HAtom expression.");
    }

    ++pos;
}

double parse_double_until(const std::string& text, std::size_t& pos, char delimiter) {
    skip_spaces(text, pos);

    const std::size_t start = pos;

    while (pos < text.size() && text[pos] != delimiter) {
        ++pos;
    }

    if (pos >= text.size()) {
        throw std::runtime_error("Malformed HAtom expression: missing numeric delimiter.");
    }

    const std::string token = text.substr(start, pos - start);

    if (token.empty()) {
        throw std::runtime_error("Malformed HAtom expression: empty numeric token.");
    }

    return std::stod(token);
}

HAtom parse_hatom_expression_at(const std::string& text, std::size_t& pos) {
    skip_spaces(text, pos);

    if (pos >= text.size()) {
        throw std::runtime_error("Malformed HAtom expression: unexpected end.");
    }

    if (text[pos] == 'A') {
        ++pos;
        expect_char(text, pos, '(');

        const double birth = parse_double_until(text, pos, ';');
        expect_char(text, pos, ';');

        const double death = parse_double_until(text, pos, ')');
        expect_char(text, pos, ')');

        return make_hatom_base(Atom1(birth, death));
    }

    if (text[pos] == 'P') {
        ++pos;
        expect_char(text, pos, '(');

        HAtom left = parse_hatom_expression_at(text, pos);
        expect_char(text, pos, ';');

        HAtom right = parse_hatom_expression_at(text, pos);
        expect_char(text, pos, ')');

        return make_hatom_pair(left, right);
    }

    throw std::runtime_error("Malformed HAtom expression: expected A or P.");
}

HAtom parse_hatom_expression(const std::string& text) {
    std::size_t pos = 0;
    HAtom atom = parse_hatom_expression_at(text, pos);
    skip_spaces(text, pos);

    if (pos != text.size()) {
        throw std::runtime_error("Malformed HAtom expression: trailing characters.");
    }

    return atom;
}

std::map<std::string, MatrixShape> read_architecture(const fs::path& path) {
    std::ifstream file = open_read(path);

    std::string line;
    std::getline(file, line);

    std::map<std::string, MatrixShape> shapes;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        const std::vector<std::string> tokens = split_csv_line(line);

        if (tokens.size() < 5) {
            throw std::runtime_error("Malformed architecture row: " + line);
        }

        const std::string parameter_name = tokens[0];
        const int dim0 = std::stoi(tokens[2]);
        const int dim1 = std::stoi(tokens[3]);

        shapes[parameter_name] = MatrixShape{dim0, dim1};
    }

    return shapes;
}

Architecture infer_architecture(const std::map<std::string, MatrixShape>& shapes) {
    auto require_shape = [&](const std::string& name) -> MatrixShape {
        auto it = shapes.find(name);
        if (it == shapes.end()) {
            throw std::runtime_error("Missing required parameter in architecture.csv: " + name);
        }
        return it->second;
    };

    const MatrixShape conv1 = require_shape("conv1_weight");
    const MatrixShape conv2 = require_shape("conv2_weight");
    const MatrixShape classifier = require_shape("classifier_weight");

    if (conv2.rows != conv1.cols || conv2.cols != conv1.cols) {
        throw std::runtime_error("Expected conv2_weight to be hidden_dim by hidden_dim.");
    }

    if (classifier.cols != conv1.cols) {
        throw std::runtime_error("Expected classifier_weight columns to equal hidden_dim.");
    }

    Architecture arch;
    arch.input_dim = conv1.rows;
    arch.hidden_dim = conv1.cols;
    arch.output_dim = classifier.rows;

    arch.input_offset = 0;
    arch.hidden1_offset = arch.input_offset + arch.input_dim;
    arch.hidden2_offset = arch.hidden1_offset + arch.hidden_dim;
    arch.output_offset = arch.hidden2_offset + arch.hidden_dim;
    arch.vertex_count = arch.output_offset + arch.output_dim;

    return arch;
}

RunEpochWeights read_parameter_weights(const fs::path& path) {
    std::ifstream file = open_read(path);

    std::string line;
    std::getline(file, line);

    RunEpochWeights weights;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        const std::vector<std::string> tokens = split_csv_line(line);

        if (tokens.size() < 7) {
            throw std::runtime_error("Malformed parameter_weights row: " + line);
        }

        const int run = std::stoi(tokens[0]);
        const int epoch = std::stoi(tokens[1]);
        const std::string parameter_name = tokens[2];
        const std::string parameter_kind = tokens[3];
        const int row = std::stoi(tokens[4]);
        const int col = std::stoi(tokens[5]);
        const double value = std::stod(tokens[6]);

        if (parameter_kind != "weight") {
            continue;
        }

        weights[run][epoch][parameter_name].push_back(WeightEntry{row, col, value});
    }

    return weights;
}

double max_abs_weight(const EpochWeights& weights) {
    double result = 0.0;

    for (const auto& [parameter_name, entries] : weights) {
        (void)parameter_name;

        for (const WeightEntry& entry : entries) {
            if (!is_finite(entry.value)) {
                throw std::runtime_error("Encountered nonfinite parameter weight.");
            }

            result = std::max(result, std::abs(entry.value));
        }
    }

    return result;
}

double weight_to_filtration_time(double value, double max_abs) {
    if (max_abs <= kWeightTolerance) {
        return 1.0;
    }

    double time = 1.0 - std::abs(value) / max_abs;

    if (time < 0.0) {
        time = 0.0;
    }

    if (time > 1.0) {
        time = 1.0;
    }

    return time;
}

void add_weight_matrix_edges(
    Graph& graph,
    const std::vector<WeightEntry>& entries,
    int source_offset,
    int target_offset,
    bool transpose,
    double max_abs,
    int& step
) {
    std::vector<std::tuple<double, int, int>> edges;
    edges.reserve(entries.size());

    for (const WeightEntry& entry : entries) {
        const int source = transpose ? source_offset + entry.col : source_offset + entry.row;
        const int target = transpose ? target_offset + entry.row : target_offset + entry.col;
        const double time = weight_to_filtration_time(entry.value, max_abs);

        edges.push_back(std::make_tuple(time, source, target));
    }

    std::sort(edges.begin(), edges.end());

    for (const auto& [time, source, target] : edges) {
        if (source == target) {
            continue;
        }

        if (!graph.has_edge(source, target)) {
            ++step;
            graph.add_edge(source, target, step, time);
        }
    }
}

Graph build_parameter_graph(const Architecture& arch, const EpochWeights& weights) {
    Graph graph(arch.vertex_count);

    const double max_abs = max_abs_weight(weights);
    int step = 0;

    auto find_entries = [&](const std::string& name) -> const std::vector<WeightEntry>& {
        auto it = weights.find(name);
        if (it == weights.end()) {
            throw std::runtime_error("Missing epoch parameter weights: " + name);
        }
        return it->second;
    };

    add_weight_matrix_edges(
        graph,
        find_entries("conv1_weight"),
        arch.input_offset,
        arch.hidden1_offset,
        false,
        max_abs,
        step
    );

    add_weight_matrix_edges(
        graph,
        find_entries("conv2_weight"),
        arch.hidden1_offset,
        arch.hidden2_offset,
        false,
        max_abs,
        step
    );

    add_weight_matrix_edges(
        graph,
        find_entries("classifier_weight"),
        arch.hidden2_offset,
        arch.output_offset,
        true,
        max_abs,
        step
    );

    return graph;
}

HDiagram compute_epoch_hdiagram(const Architecture& arch, const EpochWeights& weights) {
    const Graph graph = build_parameter_graph(arch, weights);
    PD1 pd1 = compute_H1_persistence(graph);
    pd1 = prune_low_persistence(pd1, kMinPersistence);
    return lift_pd1_to_hdiagram(pd1);
}

HDiagram prune_by_abs_coefficient(const HDiagram& diagram, double threshold) {
    HDiagram pruned;

    for (const auto& [atom, coefficient] : diagram) {
        validate_atom(atom);

        if (!is_finite(coefficient)) {
            throw std::invalid_argument("Diagram coefficient must be finite.");
        }

        if (std::abs(coefficient) >= threshold) {
            add_to_diagram(pruned, atom, coefficient);
        }
    }

    clean_diagram(pruned);
    return pruned;
}

void write_hdiagram(const HDiagram& diagram, const fs::path& path) {
    std::ofstream file = open_write(path);

    file << "level,coefficient,atom_expression,key\n";

    for (const auto& [atom, coefficient] : diagram) {
        file << atom.level << ","
             << coefficient << ","
             << csv_escape(atom_expression(atom)) << ","
             << csv_escape(atom.key) << "\n";
    }
}

HDiagram read_hdiagram(const fs::path& path) {
    std::ifstream file = open_read(path);

    std::string line;
    std::getline(file, line);

    HDiagram diagram;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        const std::vector<std::string> tokens = split_csv_line(line);

        if (tokens.size() < 3) {
            throw std::runtime_error("Malformed HDiagram row: " + line);
        }

        const int level = std::stoi(tokens[0]);
        const double coefficient = std::stod(tokens[1]);
        const HAtom atom = parse_hatom_expression(tokens[2]);

        if (atom.level != level) {
            throw std::runtime_error("Cached HDiagram atom level does not match serialized level.");
        }

        add_to_diagram(diagram, atom, coefficient);
    }

    clean_diagram(diagram);
    return diagram;
}

fs::path second_order_path(const fs::path& second_order_root, int run) {
    std::ostringstream ss;
    ss << "run_" << std::setw(2) << std::setfill('0') << run << "_second_order_hdiagram.csv";
    return second_order_root / ss.str();
}

fs::path pruned_second_order_path(const fs::path& pruned_second_order_root, int run) {
    std::ostringstream ss;
    ss << "run_" << std::setw(2) << std::setfill('0') << run
       << "_second_order_hdiagram_pruned_ge_0p10.csv";
    return pruned_second_order_root / ss.str();
}

void write_summary(
    const fs::path& path,
    const Architecture& arch,
    const HDiagram& third_order,
    double seconds
) {
    std::ofstream file = open_write(path);

    file << "input_dim,hidden_dim,output_dim,vertex_count,runs,epochs,min_persistence,"
         << "second_order_coefficient_threshold,third_order_support,total_abs_mass,seconds\n";

    file << arch.input_dim << ","
         << arch.hidden_dim << ","
         << arch.output_dim << ","
         << arch.vertex_count << ","
         << kRuns << ","
         << kEpochs << ","
         << kMinPersistence << ","
         << kSecondOrderCoefficientThreshold << ","
         << support_size(third_order) << ","
         << total_abs_mass(third_order) << ","
         << seconds << "\n";
}

void run_pipeline(const Options& options) {
    const fs::path input_root =
        fs::path(options.root) /
        "results" /
        "raw" /
        "MUTAG_GCN_parameter_graph";

    const fs::path output_root =
        fs::path(options.root) /
        "results" /
        "raw" /
        "MUTAG_GCN_third_order_diagram";

    const fs::path second_order_root = output_root / "second_order_runs";
    const fs::path pruned_second_order_root = output_root / "second_order_runs_pruned_ge_0p10";

    const fs::path third_order_path = output_root / "gcn_third_order_hdiagram_pruned_ge_0p10.csv";
    const fs::path summary_path = output_root / "gcn_third_order_summary_pruned_ge_0p10.csv";

    if (!options.force && fs::exists(third_order_path)) {
        std::cout << "Cache exists: " << third_order_path.string() << "\n";
        std::cout << "Use --force to recompute.\n";
        return;
    }

    fs::create_directories(output_root);
    fs::create_directories(second_order_root);
    fs::create_directories(pruned_second_order_root);

    Timer timer;
    timer.start();

    const auto shapes = read_architecture(input_root / "architecture.csv");
    const Architecture arch = infer_architecture(shapes);

    RunEpochWeights all_weights;
    bool weights_loaded = false;

    std::vector<HDiagram> run_second_order_diagrams;
    run_second_order_diagrams.reserve(kRuns);

    for (int run = 0; run < kRuns; ++run) {
        const fs::path cached_second_order_path = second_order_path(second_order_root, run);
        const fs::path cached_pruned_path = pruned_second_order_path(pruned_second_order_root, run);

        HDiagram second_order;

        if (!options.force && fs::exists(cached_pruned_path)) {
            second_order = read_hdiagram(cached_pruned_path);

            std::cout << "run=" << run
                      << " loaded_pruned_second_order_support=" << support_size(second_order)
                      << " loaded_pruned_second_order_abs_mass=" << total_abs_mass(second_order)
                      << "\n";
        } else if (fs::exists(cached_second_order_path)) {
            HDiagram full_second_order = read_hdiagram(cached_second_order_path);

            const std::size_t full_support = support_size(full_second_order);
            const double full_abs_mass = total_abs_mass(full_second_order);

            second_order = prune_by_abs_coefficient(
                full_second_order,
                kSecondOrderCoefficientThreshold
            );

            write_hdiagram(second_order, cached_pruned_path);

            std::cout << "run=" << run
                      << " loaded_full_second_order_support=" << full_support
                      << " loaded_full_second_order_abs_mass=" << full_abs_mass
                      << " pruned_second_order_support=" << support_size(second_order)
                      << " pruned_second_order_abs_mass=" << total_abs_mass(second_order)
                      << " threshold=" << kSecondOrderCoefficientThreshold
                      << " cached_pruned=" << cached_pruned_path.string()
                      << "\n";
        } else {
            if (!weights_loaded) {
                all_weights = read_parameter_weights(input_root / "parameter_weights.csv");
                weights_loaded = true;
            }

            Timer run_timer;
            run_timer.start();

            auto run_it = all_weights.find(run);

            if (run_it == all_weights.end()) {
                throw std::runtime_error(
                    "Missing run in parameter_weights.csv: " + std::to_string(run)
                );
            }

            std::vector<HDiagram> epoch_diagrams;
            epoch_diagrams.reserve(kEpochs + 1);

            for (int epoch = 0; epoch <= kEpochs; ++epoch) {
                auto epoch_it = run_it->second.find(epoch);

                if (epoch_it == run_it->second.end()) {
                    throw std::runtime_error(
                        "Missing epoch in parameter_weights.csv: run=" +
                        std::to_string(run) +
                        ", epoch=" +
                        std::to_string(epoch)
                    );
                }

                epoch_diagrams.push_back(compute_epoch_hdiagram(arch, epoch_it->second));

                std::cout << "run=" << run
                          << " epoch=" << epoch
                          << " pd1_support=" << support_size(epoch_diagrams.back())
                          << "\n";
            }

            std::vector<HDiagram> virtual_epoch_diagrams;
            virtual_epoch_diagrams.reserve(kEpochs);

            for (int epoch = 1; epoch <= kEpochs; ++epoch) {
                HDiagram virtual_diagram =
                    subtract_diagrams(epoch_diagrams[epoch], epoch_diagrams[epoch - 1]);

                clean_diagram(virtual_diagram);
                virtual_epoch_diagrams.push_back(virtual_diagram);
            }

            Timer second_order_timer;
            second_order_timer.start();

            HDiagram full_second_order = mean_higher_order_explicit(virtual_epoch_diagrams);
            clean_diagram(full_second_order);

            const double second_order_seconds = second_order_timer.stop_seconds();

            write_hdiagram(full_second_order, cached_second_order_path);

            second_order = prune_by_abs_coefficient(
                full_second_order,
                kSecondOrderCoefficientThreshold
            );

            write_hdiagram(second_order, cached_pruned_path);

            const double run_seconds = run_timer.stop_seconds();

            std::cout << "run=" << run
                      << " full_second_order_support=" << support_size(full_second_order)
                      << " full_second_order_abs_mass=" << total_abs_mass(full_second_order)
                      << " pruned_second_order_support=" << support_size(second_order)
                      << " pruned_second_order_abs_mass=" << total_abs_mass(second_order)
                      << " second_order_seconds=" << second_order_seconds
                      << " run_seconds=" << run_seconds
                      << " cached_full=" << cached_second_order_path.string()
                      << " cached_pruned=" << cached_pruned_path.string()
                      << "\n";
        }

        run_second_order_diagrams.push_back(second_order);
    }

    Timer third_order_timer;
    third_order_timer.start();

    HDiagram third_order = mean_higher_order_explicit(run_second_order_diagrams);
    clean_diagram(third_order);

    const double third_order_seconds = third_order_timer.stop_seconds();
    const double seconds = timer.stop_seconds();

    write_hdiagram(third_order, third_order_path);
    write_summary(summary_path, arch, third_order, seconds);

    std::cout << "third_order_support=" << support_size(third_order)
              << " third_order_abs_mass=" << total_abs_mass(third_order)
              << " third_order_seconds=" << third_order_seconds
              << " total_seconds=" << seconds
              << "\n";

    std::cout << "Wrote " << third_order_path.string() << "\n";
    std::cout << "Wrote " << summary_path.string() << "\n";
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