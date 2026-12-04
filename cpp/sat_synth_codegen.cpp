#include "datasets.hpp"
#include "program.hpp"
#include "symbolic_verifier.hpp"

#include <cxxopts.hpp>

#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

// The number of cell states of an automaton: fixed, or `--states` within [minimum, ...) with a default.
struct DatasetInfo {
    int default_states;
    // The fewest states that `--states` may ask for; unset if the automaton has a fixed number of states.
    std::optional<int> minimum_states = std::nullopt;
};

const std::unordered_map<std::string, DatasetInfo> supported_datasets{
    {"gol", {.default_states = 2}},
    {"life", {.default_states = 2}},
    {"life-compressed", {.default_states = 2}},
    {"maze", {.default_states = 2}},
    {"maze-compressed", {.default_states = 2}},
    {"brian", {.default_states = 3}},
    {"brian-compressed", {.default_states = 3}},
    {"fire", {.default_states = 4}},
    {"fire-compressed", {.default_states = 4}},
    {"wire", {.default_states = 4}},
    {"wire-compressed", {.default_states = 4}},
    {"excitable", {.default_states = 8, .minimum_states = 3}},
    {"excitable-compressed", {.default_states = 8, .minimum_states = 3}},
    {"cyclic", {.default_states = 32, .minimum_states = 2}},
    {"cyclic-compressed", {.default_states = 32, .minimum_states = 2}},
    {"fluid", {.default_states = 16}},
    {"critters", {.default_states = 2}},
    {"traffic", {.default_states = 3}},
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
        if (entry == supported_datasets.end()) {
            throw std::runtime_error(std::format("Unsupported cellular automaton dataset: {}", dataset));
        }
        const DatasetInfo &info = entry->second;
        const int states = args.count("states") != 0 ? args["states"].as<int>() : info.default_states;
        if (states < info.minimum_states.value_or(info.default_states) ||
            (!info.minimum_states.has_value() && states != info.default_states)) {
            throw std::runtime_error(std::format("Invalid state count for dataset: {}", dataset));
        }

        nlohmann::json config = default_dataset_config(dataset);
        if (info.minimum_states.has_value()) config[dataset]["states"] = states;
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
