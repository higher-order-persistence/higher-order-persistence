#ifndef VPD_IO_HPP
#define VPD_IO_HPP

#include "../data/graph.hpp"
#include "diagrams.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>

namespace vpd {

inline void ensure_parent_directory(const std::string& path) {
    const std::filesystem::path file_path(path);
    const std::filesystem::path parent = file_path.parent_path();

    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

inline std::ofstream open_output_file(const std::string& path) {
    ensure_parent_directory(path);

    std::ofstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open output file: " + path);
    }

    file << std::setprecision(17);
    return file;
}

inline void write_graph_csv(const Graph& graph, const std::string& path) {
    std::ofstream file = open_output_file(path);

    file << "u,v,time\n";

    for (const Edge& edge : graph.get_edges()) {
        file << edge.u << "," << edge.v << "," << edge.time << "\n";
    }
}

inline void write_pd1_csv(const PD1& diagram, const std::string& path) {
    std::ofstream file = open_output_file(path);

    file << "birth,death,multiplicity\n";

    for (const auto& [atom, coefficient] : diagram) {
        file << atom.birth << "," << atom.death << "," << coefficient << "\n";
    }
}

inline void write_vpd1_csv(const VPD1& diagram, const std::string& path) {
    write_pd1_csv(diagram, path);
}

inline void write_vpd2_csv(const VPD2& diagram, const std::string& path) {
    std::ofstream file = open_output_file(path);

    file << "left_birth,left_death,right_birth,right_death,coefficient\n";

    for (const auto& [atom, coefficient] : diagram) {
        file << atom.left.birth << ","
             << atom.left.death << ","
             << atom.right.birth << ","
             << atom.right.death << ","
             << coefficient << "\n";
    }
}

inline void write_timing_row_csv(
    const std::string& path,
    const std::map<std::string, std::string>& string_fields,
    const std::map<std::string, double>& numeric_fields
) {
    const bool file_exists = std::filesystem::exists(path);
    std::ofstream file;

    ensure_parent_directory(path);
    file.open(path, std::ios::app);

    if (!file.is_open()) {
        throw std::runtime_error("Could not open timing file: " + path);
    }

    file << std::setprecision(17);

    if (!file_exists) {
        bool first = true;

        for (const auto& [key, value] : string_fields) {
            (void)value;
            if (!first) {
                file << ",";
            }
            file << key;
            first = false;
        }

        for (const auto& [key, value] : numeric_fields) {
            (void)value;
            if (!first) {
                file << ",";
            }
            file << key;
            first = false;
        }

        file << "\n";
    }

    bool first = true;

    for (const auto& [key, value] : string_fields) {
        (void)key;
        if (!first) {
            file << ",";
        }
        file << value;
        first = false;
    }

    for (const auto& [key, value] : numeric_fields) {
        (void)key;
        if (!first) {
            file << ",";
        }
        file << value;
        first = false;
    }

    file << "\n";
}

}  // namespace vpd

#endif