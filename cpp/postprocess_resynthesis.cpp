// Local SAT resynthesis: re-derive a small connected group of instructions (a window) with one instruction less.
//
// A window is a root instruction plus operands that are read by no instruction outside the window. Its local
// specification is a truth table over the sources it reads from outside:
//   - only input patterns that occur on the example basis are constrained (satisfiability don't-cares),
//   - a window whose only externally visible instruction is its root is constrained only where the root is
//     observable (observability don't-cares).
// The table has at most 2^inputs rows no matter how many examples there are, which keeps the exact-synthesis
// query small, and windows with equal tables share one cached answer.

#include "postprocess_internal.hpp"

#include "analysis.hpp"
#include "encoding.hpp"
#include "mask.hpp"
#include "postprocess.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <z3++.h>

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

// Window inputs and outputs are packed into the bits of a row.
constexpr std::size_t kMaxWindowPorts = std::numeric_limits<std::uint64_t>::digits;
constexpr std::uint64_t kAllPorts = ~std::uint64_t{0};

struct Window {
    std::vector<int> nodes;    // sorted sources of the instructions to replace
    std::vector<int> inputs;   // sorted non-constant sources read from outside the window
    std::vector<int> outputs;  // sorted window nodes that are read outside the window or are program outputs
};

// What a replacement for a window has to compute.
struct WindowFunction {
    struct Row {
        std::uint64_t outputs = 0;  // bit i = required value of outputs[i]
        std::uint64_t care = 0;     // bit i = whether outputs[i] is constrained on this row
    };
    std::size_t num_inputs = 0;
    std::size_t num_outputs = 0;
    std::map<std::uint64_t, Row> rows;  // keyed by input pattern, bit i = value of inputs[i]
};

bool is_instruction(const Program &program, int num_inputs, int source) {
    return is_temp_source(source, num_inputs, static_cast<int>(program.instrs.size()));
}

const Instruction &instruction_at(const Program &program, int num_inputs, int source) {
    return program.instrs[static_cast<std::size_t>(temp_index_from_source(source, num_inputs))];
}

// Every way to grow {root} into a window of `size` instructions (or into the maximal window, if that is smaller)
// by repeatedly adding an operand that no instruction outside the window reads.
std::vector<std::vector<int>> rooted_windows(int root, const Program &program, int num_inputs,
                                             const std::vector<std::vector<int>> &users, std::size_t size) {
    std::set<std::vector<int>> complete;
    std::set<std::set<int>> visited;
    std::vector<std::set<int>> pending{{root}};
    while (!pending.empty()) {
        const std::set<int> selected = std::move(pending.back());
        pending.pop_back();
        if (!visited.insert(selected).second) continue;

        std::vector<std::set<int>> grown;
        if (selected.size() < size) {
            for (const int node : selected) {
                for (const int operand : operands(instruction_at(program, num_inputs, node))) {
                    if (!is_instruction(program, num_inputs, operand) || selected.contains(operand)) continue;
                    const bool read_only_inside = std::ranges::all_of(
                        users[static_cast<std::size_t>(operand)], [&](int user) { return selected.contains(user); });
                    if (!read_only_inside) continue;
                    grown.push_back(selected);
                    grown.back().insert(operand);
                }
            }
        }
        if (grown.empty()) {
            complete.insert(std::vector<int>(selected.begin(), selected.end()));
        } else {
            pending.insert(pending.end(), std::make_move_iterator(grown.begin()),
                           std::make_move_iterator(grown.end()));
        }
    }
    return {complete.begin(), complete.end()};
}

Window make_window(std::vector<int> nodes, const Program &program, int num_inputs,
                   const std::vector<std::vector<int>> &users, const std::set<int> &program_outputs) {
    Window window;
    const std::set<int> node_set(nodes.begin(), nodes.end());
    std::set<int> inputs;
    for (const int node : nodes) {
        for (const int operand : operands(instruction_at(program, num_inputs, node))) {
            if (operand != kSourceConstantOne && !node_set.contains(operand)) inputs.insert(operand);
        }
        const bool read_outside = std::ranges::any_of(users[static_cast<std::size_t>(node)],
                                                      [&](int user) { return !node_set.contains(user); });
        if (read_outside || program_outputs.contains(node)) window.outputs.push_back(node);
    }
    window.nodes = std::move(nodes);
    window.inputs.assign(inputs.begin(), inputs.end());
    return window;
}

WindowFunction window_function(const Window &window, BaseSimulation &simulation) {
    WindowFunction function{.num_inputs = window.inputs.size(), .num_outputs = window.outputs.size(), .rows = {}};
    // If the root is the only visible instruction, nothing else of the window can be seen from outside, so the
    // root's observability is the window's. Several visible instructions could mask each other's changes, so
    // such windows are reproduced exactly.
    const PackedMask *observable =
        window.outputs.size() == 1 ? &simulation.observability(window.outputs.front()) : nullptr;
    const std::size_t width = simulation.packed().width;
    // The caller rules out windows without outputs, so the shift is narrower than a row.
    const std::uint64_t all_outputs = kAllPorts >> (kMaxWindowPorts - window.outputs.size());

    std::vector<std::uint64_t> input_words(window.inputs.size());
    std::vector<std::uint64_t> output_words(window.outputs.size());
    for (std::size_t word = 0; word * kMaskWordBits < width; ++word) {
        for (std::size_t idx = 0; idx < window.inputs.size(); ++idx) {
            input_words[idx] = simulation.value(window.inputs[idx]).word(word);
        }
        for (std::size_t idx = 0; idx < window.outputs.size(); ++idx) {
            output_words[idx] = simulation.value(window.outputs[idx]).word(word);
        }
        const std::uint64_t observable_word = observable == nullptr ? kAllPorts : observable->word(word);
        const std::size_t bits = std::min(kMaskWordBits, width - word * kMaskWordBits);
        for (std::size_t bit = 0; bit < bits; ++bit) {
            std::uint64_t pattern = 0;
            for (std::size_t idx = 0; idx < input_words.size(); ++idx) {
                pattern |= ((input_words[idx] >> bit) & 1U) << idx;
            }
            WindowFunction::Row &row = function.rows[pattern];
            if (((observable_word >> bit) & 1U) == 0 || row.care != 0) continue;
            for (std::size_t idx = 0; idx < output_words.size(); ++idx) {
                row.outputs |= ((output_words[idx] >> bit) & 1U) << idx;
            }
            row.care = all_outputs;
        }
    }
    return function;
}

// A lower bound on the number of gates of any implementation. An input is essential if two constrained rows
// differ only in that input and yet disagree on an output. A connected circuit over m essential inputs needs at
// least m - 1 two-input gates, and a circuit has at most one useful connected component per output. A lookup
// table connects up to three sources, which halves the bound.
std::size_t gate_lower_bound(const WindowFunction &function, bool lut3) {
    std::size_t essential = 0;
    for (std::size_t input = 0; input < function.num_inputs; ++input) {
        const std::uint64_t bit = std::uint64_t{1} << input;
        const bool is_essential = std::ranges::any_of(function.rows, [&](const auto &entry) {
            const auto &[pattern, row] = entry;
            if ((pattern & bit) != 0) return false;
            const auto other = function.rows.find(pattern | bit);
            return other != function.rows.end() &&
                   ((row.outputs ^ other->second.outputs) & row.care & other->second.care) != 0;
        });
        if (is_essential) ++essential;
    }
    const std::size_t two_input_gates = essential > function.num_outputs ? essential - function.num_outputs : 0;
    return lut3 ? (two_input_gates + 1) / 2 : two_input_gates;
}

// The cache belongs to one post-processing run, which uses one kind of instruction throughout.
std::string cache_key(const WindowFunction &function, std::size_t program_length) {
    std::string key = std::format("{}/{}/{}", function.num_inputs, function.num_outputs, program_length);
    for (const auto &[pattern, row] : function.rows) {
        if (row.care == 0) continue;
        std::format_to(std::back_inserter(key), ";{}:{}:{}", pattern, row.outputs, row.care);
    }
    return key;
}

struct SynthesisResult {
    std::optional<Program> program;  // over local sources: the constant, the window inputs, local instructions
    bool decided = true;             // false if the solver gave up, e.g. on a timeout
};

SynthesisResult synthesize(const WindowFunction &function, std::size_t program_length, bool lut3,
                           std::optional<int> timeout_ms) {
    std::vector<std::pair<std::uint64_t, WindowFunction::Row>> rows;
    for (const auto &entry : function.rows) {
        if (entry.second.care != 0) rows.emplace_back(entry);
    }
    if (rows.empty()) rows.emplace_back(0, WindowFunction::Row{});  // nothing is observable: any program will do

    const ProgramSpec spec{.num_inputs = static_cast<int>(function.num_inputs),
                           .num_outputs = static_cast<int>(function.num_outputs),
                           .program_length = static_cast<int>(program_length),
                           .lut3 = lut3};
    const auto width = static_cast<unsigned>(rows.size());
    std::vector<PackedMask> inputs(function.num_inputs, PackedMask(width));
    std::vector<PackedMask> expected(function.num_outputs, PackedMask(width));
    std::vector<PackedMask> care(function.num_outputs, PackedMask(width));
    for (std::size_t row_idx = 0; row_idx < rows.size(); ++row_idx) {
        const auto &[pattern, row] = rows[row_idx];
        for (std::size_t idx = 0; idx < function.num_inputs; ++idx) {
            if (((pattern >> idx) & 1U) != 0) inputs[idx].set(row_idx);
        }
        for (std::size_t idx = 0; idx < function.num_outputs; ++idx) {
            if (((row.outputs >> idx) & 1U) != 0) expected[idx].set(row_idx);
            if (((row.care >> idx) & 1U) != 0) care[idx].set(row_idx);
        }
    }

    z3::context ctx;
    z3::solver solver = make_solver(ctx);
    add_exprs(solver, build_program(ctx, spec, EncodingOptions{}));
    const PackedTestEncoding test = build_packed_test(ctx, inputs, "window", spec, EncodingOptions{});
    add_exprs(solver, test.constraints);
    for (std::size_t idx = 0; idx < function.num_outputs; ++idx) {
        solver.add((test.outputs[idx] & packed_mask_value(ctx, care[idx])) ==
                   packed_mask_value(ctx, expected[idx] & care[idx]));
    }
    if (timeout_ms.has_value()) solver.set("timeout", static_cast<unsigned>(*timeout_ms));

    const z3::check_result result = solver.check();
    if (result == z3::sat) return {.program = extract_program(ctx, solver.get_model(), spec), .decided = true};
    return {.program = std::nullopt, .decided = result == z3::unsat};
}

// Splices a local program in place of the window: its instructions get fresh keys and the readers of the old
// window outputs are rerouted, which leaves the old window instructions unreachable.
ProgramDag replace_window(const ProgramDag &base, int num_inputs, const Window &window, const Program &local) {
    ProgramDag dag = base;
    const int first_fresh = fresh_source(base, num_inputs);
    const auto num_window_inputs = static_cast<int>(window.inputs.size());
    const auto translate = [&](int local_source) {
        if (local_source == kSourceConstantOne) return kSourceConstantOne;
        if (local_source <= num_window_inputs) return window.inputs[static_cast<std::size_t>(local_source - 1)];
        return first_fresh + temp_index_from_source(local_source, num_window_inputs);
    };

    std::map<int, int> rerouted;
    for (std::size_t idx = 0; idx < window.outputs.size(); ++idx) {
        rerouted[window.outputs[idx]] = translate(local.outputs[idx]);
    }
    const auto reroute = [&](int &source) {
        if (const auto it = rerouted.find(source); it != rerouted.end()) source = it->second;
    };
    for (auto &[source, instr] : dag.nodes) for_each_operand(instr, reroute);
    std::ranges::for_each(dag.outputs, reroute);
    for (std::size_t idx = 0; idx < local.instrs.size(); ++idx) {
        Instruction instr = local.instrs[idx];
        for_each_operand(instr, [&](int &operand) { operand = translate(operand); });
        dag.nodes[first_fresh + static_cast<int>(idx)] = instr;
    }
    return dag;
}

}  // namespace

void generate_resynthesis_candidates(GeneratorContext &context, GeneratorRun &run) {
    const Program &base = context.base;
    const int num_inputs = context.num_inputs;
    const std::size_t max_nodes = context.options.resynthesis_maxnodes;
    const std::size_t patience = context.options.resynthesis_patience;
    if (base.instrs.size() < kMinResynthesisMaxNodes || max_nodes < kMinResynthesisMaxNodes) return;

    const std::vector<std::vector<int>> users = source_users(base, num_inputs);
    const std::set<int> program_outputs(base.outputs.begin(), base.outputs.end());
    const ProgramDag base_dag = to_dag(base, num_inputs);

    std::set<std::vector<int>> seen_windows;
    std::size_t resynthesized = 0;
    for (std::size_t instr_idx = 0; instr_idx < base.instrs.size(); ++instr_idx) {
        const int root = temp_source(static_cast<int>(instr_idx), num_inputs);
        for (std::vector<int> &nodes : rooted_windows(root, base, num_inputs, users, max_nodes)) {
            if (run.done() || (patience != 0 && resynthesized >= patience)) return;
            if (nodes.size() < kMinResynthesisMaxNodes || !seen_windows.insert(nodes).second) continue;
            const Window window = make_window(std::move(nodes), base, num_inputs, users, program_outputs);
            if (window.inputs.empty() || window.outputs.empty() || window.inputs.size() > kMaxWindowPorts ||
                window.outputs.size() > kMaxWindowPorts) {
                continue;
            }
            run.consider();
            const std::size_t target_length = window.nodes.size() - 1;

            const WindowFunction function = window_function(window, context.simulation);
            if (gate_lower_bound(function, context.options.lut3) > target_length) {
                if (context.profile != nullptr) ++context.profile->post_processing_resynthesis_windows_pruned;
                continue;
            }
            const std::string key = cache_key(function, target_length);
            auto cached = context.resynthesis_cache.find(key);
            if (cached != context.resynthesis_cache.end()) {
                if (context.profile != nullptr) ++context.profile->post_processing_resynthesis_windows_cached;
            } else {
                const std::optional<int> timeout_ms = run.remaining_timeout_ms();
                if (timeout_ms == 0) return;
                SynthesisResult result = synthesize(function, target_length, context.options.lut3, timeout_ms);
                if (!result.decided) continue;
                cached = context.resynthesis_cache.emplace(key, std::move(result.program)).first;
            }
            if (!cached->second.has_value()) continue;
            if (context.profile != nullptr) ++context.profile->post_processing_resynthesis_windows_sat;
            run.submit(replace_window(base_dag, num_inputs, window, *cached->second));
            ++resynthesized;
        }
    }
}
