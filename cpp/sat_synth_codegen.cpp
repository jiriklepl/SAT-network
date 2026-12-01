#include "datasets.hpp"
#include "program.hpp"
#include "symbolic_verifier.hpp"

#include <cxxopts.hpp>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

struct DatasetInfo {
    int default_states;
    bool configurable_states;
};

const std::unordered_map<std::string, DatasetInfo> supported_datasets{
    {"gol", {2, false}},
    {"life", {2, false}},
    {"life-compressed", {2, false}},
    {"maze", {2, false}},
    {"maze-compressed", {2, false}},
    {"brian", {3, false}},
    {"brian-compressed", {3, false}},
    {"fire", {4, false}},
    {"fire-compressed", {4, false}},
    {"wire", {4, false}},
    {"wire-compressed", {4, false}},
    {"excitable", {8, true}},
    {"excitable-compressed", {8, true}},
    {"cyclic", {32, true}},
    {"cyclic-compressed", {32, true}},
};

}  // namespace

int main(int argc, char **argv) {
    try {
        cxxopts::Options options("sat_synth_codegen", "Generate a word-parallel C++ rule from a solver program");
        options.add_options()
            ("dataset", "Built-in cellular automaton dataset", cxxopts::value<std::string>())
            ("program", "Input program file", cxxopts::value<std::string>())
            ("name", "Identifier for the generated rule", cxxopts::value<std::string>())
            ("output", "Generated header path", cxxopts::value<std::string>())
            ("states", "Number of automaton states", cxxopts::value<int>())
            ("lut3-expressions", "Write lookup tables as logic expressions of their operands a, b, c instead of bytes")
            ("h,help", "Print usage");
        const auto args = options.parse(argc, argv);
        if (args.count("help") != 0) {
            std::cout << options.help();
            return 0;
        }
        for (const char *required : {"dataset", "program", "name", "output"}) {
            if (args.count(required) == 0) throw std::runtime_error(std::string("Missing --") + required);
        }

        const std::string dataset = args["dataset"].as<std::string>();
        const auto entry = supported_datasets.find(dataset);
        if (entry == supported_datasets.end()) throw std::runtime_error("Unsupported cellular automaton dataset: " + dataset);
        const int states = args.count("states") != 0 ? args["states"].as<int>() : entry->second.default_states;
        const int minimum_states = dataset.starts_with("excitable") ? 3 : 2;
        if (states < minimum_states || (!entry->second.configurable_states && states != entry->second.default_states)) {
            throw std::runtime_error("Invalid state count for dataset: " + dataset);
        }

        nlohmann::json config = default_dataset_config(dataset);
        if (entry->second.configurable_states) config[dataset]["states"] = states;
        const Config specification = build_dataset_from_config(config);
        std::ifstream input(args["program"].as<std::string>());
        if (!input) throw std::runtime_error("Could not open program file");
        const Program program = parse_program(input, specification.num_inputs, specification.num_outputs);
        if (!verify_program(program, specification.examples, specification.num_inputs, specification.num_outputs).empty()) {
            throw std::runtime_error("Program does not match the dataset examples");
        }
        if (!specification.fully_materialized) {
            if (!specification.quantified) throw std::runtime_error("Cannot verify an incomplete dataset");
            SymbolicVerifier verifier(specification.quantified);
            if (!verifier.find_counterexamples(program).empty()) {
                throw std::runtime_error("Program does not match the full dataset domain");
            }
        }

        std::ofstream output(args["output"].as<std::string>());
        if (!output) throw std::runtime_error("Could not open generated header for writing");
        emit_program_cpp(output, program, specification.num_inputs, args["name"].as<std::string>(),
                         args.count("lut3-expressions") != 0 ? LutTableStyle::Expression : LutTableStyle::Byte);
        if (!output) throw std::runtime_error("Failed to write generated header");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "sat_synth_codegen: " << error.what() << '\n';
        return 1;
    }
}
