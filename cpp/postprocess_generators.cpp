// Simulation-guided candidate generators. Each proposes single-step rewrites of a base program that preserve its
// outputs on the example basis.
//
// All three rely on the observability mask of the rewritten source (see analysis.hpp): a new value only has to
// agree with the old one on the examples where the source can influence a cared-for output.

#include "postprocess_internal.hpp"

#include "analysis.hpp"
#include "mask.hpp"
#include "postprocess.hpp"
#include "program.hpp"

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <random>
#include <string>
#include <vector>

namespace {

// A reproducible seed that differs between base programs and between their instructions.
std::uint64_t stable_seed(unsigned base_seed, const std::string &key, std::size_t salt) {
    std::uint64_t hash = static_cast<std::uint64_t>(base_seed) ^ (salt + 0x9e3779b97f4a7c15ULL);
    for (const char ch : key) {
        hash ^= static_cast<unsigned char>(ch);
        hash *= 1099511628211ULL;
    }
    return hash;
}

// True when `op(left, right)` equals `current` wherever `care` is set.
bool operator_result_agrees(int op, const PackedMask &left, const PackedMask &right, const PackedMask &current,
                            const PackedMask &care) {
    const auto left_words = left.words();
    const auto right_words = right.words();
    const auto current_words = current.words();
    const auto care_words = care.words();
    for (std::size_t idx = 0; idx < current_words.size(); ++idx) {
        const std::uint64_t result = apply_operator_word(op, left_words[idx], right_words[idx]);
        if (((result ^ current_words[idx]) & care_words[idx]) != 0) return false;
    }
    return true;
}

int source_count(const Program &program, int num_inputs) {
    return temp_source(static_cast<int>(program.instrs.size()), num_inputs);
}

}  // namespace

// Substitution: reroute every use of an instruction to another existing source that is indistinguishable from it
// where it is observable. The instruction dies, together with whatever only it kept alive. This subsumes merging
// equal-valued sources and every algebraic identity whose result already exists in the program (idempotence,
// absorption, XOR cancellation, constants, ...).
void generate_substitution_candidates(GeneratorContext &context, GeneratorRun &run) {
    const Program &base = context.base;
    const int num_inputs = context.num_inputs;
    const int sources = source_count(base, num_inputs);
    BaseSimulation &simulation = context.simulation;
    const ProgramDag base_dag = to_dag(base, num_inputs);

    for (int target = temp_source(0, num_inputs); target < sources && !run.done(); ++target) {
        // The replacement may be a later source, provided it does not depend on the target.
        const std::vector<bool> depends_on_target = transitive_fanout(base, num_inputs, target);
        for (int replacement = 0; replacement < sources && !run.done(); ++replacement) {
            if (depends_on_target[static_cast<std::size_t>(replacement)]) continue;
            run.consider();
            if (!agree_on(simulation.value(target), simulation.value(replacement), simulation.observability(target))) {
                continue;
            }
            ProgramDag candidate = base_dag;
            for (auto &[source, instr] : candidate.nodes) {
                if (instr.s1 == target) instr.s1 = replacement;
                if (instr.s2 == target) instr.s2 = replacement;
            }
            std::ranges::replace(candidate.outputs, target, replacement);
            run.submit(candidate);
        }
    }
}

// Output selection: point one output at an earlier source that matches it on the cared-for examples. Unlike
// substitution this moves a single use, so the old source may survive; it then becomes less observable, which
// gives the other generators more freedom in the next round.
void generate_output_select_candidates(GeneratorContext &context, GeneratorRun &run) {
    const Program &base = context.base;
    BaseSimulation &simulation = context.simulation;
    const ProgramDag base_dag = to_dag(base, context.num_inputs);

    for (std::size_t out_idx = 0; out_idx < base.outputs.size(); ++out_idx) {
        const PackedMask care = ~simulation.packed().output_dont_care_masks[out_idx];
        const PackedMask &expected = simulation.packed().output_values[out_idx];
        for (int source = 0; source < base.outputs[out_idx] && !run.done(); ++source) {
            run.consider();
            if (!agree_on(simulation.value(source), expected, care)) continue;
            ProgramDag candidate = base_dag;
            candidate.outputs[out_idx] = source;
            run.submit(candidate);
        }
    }
}

// Replacement: recompute one instruction as a different gate over two existing sources (single-gate
// resubstitution). The new gate may compute a different function as long as the difference is unobservable. The
// program does not grow, and it shrinks whenever the old operands become dead.
//
// Alternatives are tried in a seeded random order; `replace_patience` bounds how many output-preserving ones are
// materialized per instruction.
void generate_replacement_candidates(GeneratorContext &context, GeneratorRun &run) {
    const Program &base = context.base;
    const int num_inputs = context.num_inputs;
    const int sources = source_count(base, num_inputs);
    const std::size_t patience = context.options.replace_patience;
    BaseSimulation &simulation = context.simulation;
    const ProgramDag base_dag = to_dag(base, num_inputs);

    for (std::size_t instr_idx = 0; instr_idx < base.instrs.size() && !run.done(); ++instr_idx) {
        const int target = temp_source(static_cast<int>(instr_idx), num_inputs);
        const Instruction &current = base.instrs[instr_idx];
        const std::vector<bool> depends_on_target = transitive_fanout(base, num_inputs, target);

        std::vector<int> operands;
        for (int source = 0; source < sources; ++source) {
            if (!depends_on_target[static_cast<std::size_t>(source)]) operands.push_back(source);
        }
        // XOR(1, 1) is the only way to spell constant false; no other gate benefits from equal operands.
        std::vector<Instruction> alternatives{{kOpXor, kSourceConstantOne, kSourceConstantOne}};
        for (const LogicOperator &op : logic_operators()) {
            for (std::size_t first = 0; first < operands.size(); ++first) {
                for (std::size_t second = first + 1; second < operands.size(); ++second) {
                    const Instruction alternative{op.code, operands[first], operands[second]};
                    if (alternative.op == current.op && alternative.s1 == current.s1 && alternative.s2 == current.s2) {
                        continue;
                    }
                    alternatives.push_back(alternative);
                }
            }
        }
        std::mt19937_64 rng(stable_seed(context.options.random_seed, context.base_key, instr_idx));
        std::ranges::shuffle(alternatives, rng);

        std::size_t materialized = 0;
        for (const Instruction &alternative : alternatives) {
            if (run.done() || (patience != 0 && materialized >= patience)) break;
            run.consider();
            if (!operator_result_agrees(alternative.op, simulation.value(alternative.s1),
                                        simulation.value(alternative.s2), simulation.value(target),
                                        simulation.observability(target))) {
                continue;
            }
            ProgramDag candidate = base_dag;
            candidate.nodes[target] = alternative;
            run.submit(candidate);
            ++materialized;
        }
    }
}
