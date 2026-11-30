#include "analysis.hpp"

#include "mask.hpp"
#include "program.hpp"

#include <boost/dynamic_bitset.hpp>

#include <cmath>
#include <cstddef>

#include <algorithm>
#include <span>
#include <vector>

namespace {

std::size_t source_count(const Program &program, int num_inputs) {
    return static_cast<std::size_t>(num_inputs) + 1 + program.instrs.size();
}

std::size_t at(int source) {
    return static_cast<std::size_t>(source);
}

}  // namespace

std::vector<int> source_depths(const Program &program, int num_inputs) {
    std::vector<int> depths(at(num_inputs) + 1, 0);
    depths.reserve(source_count(program, num_inputs));
    for (const Instruction &instr : program.instrs) {
        int deepest = 0;
        for (const int operand : operands(instr)) deepest = std::max(deepest, depths[at(operand)]);
        depths.push_back(deepest + 1);
    }
    return depths;
}

std::vector<double> source_tree_sizes(const Program &program, int num_inputs) {
    std::vector<double> sizes(at(num_inputs) + 1, 0.0);
    sizes.reserve(source_count(program, num_inputs));
    for (const Instruction &instr : program.instrs) {
        double size = 1.0;
        for (const int operand : operands(instr)) size += sizes[at(operand)];
        sizes.push_back(size);
    }
    return sizes;
}

std::vector<int> output_cone_sizes(const Program &program, int num_inputs) {
    const int length = static_cast<int>(program.instrs.size());
    std::vector<int> sizes;
    sizes.reserve(program.outputs.size());
    std::vector<bool> visited(program.instrs.size());
    std::vector<int> to_visit;

    for (const int output : program.outputs) {
        std::ranges::fill(visited, false);
        int cone_size = 0;
        to_visit.assign(1, output);
        while (!to_visit.empty()) {
            const int source = to_visit.back();
            to_visit.pop_back();
            if (!is_temp_source(source, num_inputs, length)) continue;
            const auto idx = at(temp_index_from_source(source, num_inputs));
            if (visited[idx]) continue;
            visited[idx] = true;
            ++cone_size;
            for (const int operand : operands(program.instrs[idx])) to_visit.push_back(operand);
        }
        sizes.push_back(cone_size);
    }
    return sizes;
}

std::vector<int> instruction_fanouts(const Program &program, int num_inputs) {
    const int length = static_cast<int>(program.instrs.size());
    std::vector<int> fanouts(program.instrs.size(), 0);
    const auto count_use = [&](int source) {
        if (is_temp_source(source, num_inputs, length)) ++fanouts[at(temp_index_from_source(source, num_inputs))];
    };
    for (const Instruction &instr : program.instrs) {
        for (const int operand : operands(instr)) count_use(operand);
    }
    for (const int output : program.outputs) {
        count_use(output);
    }
    return fanouts;
}

std::vector<std::vector<int>> source_users(const Program &program, int num_inputs) {
    std::vector<std::vector<int>> users(source_count(program, num_inputs));
    for (std::size_t idx = 0; idx < program.instrs.size(); ++idx) {
        const int user = temp_source(static_cast<int>(idx), num_inputs);
        for (const int operand : operands(program.instrs[idx])) {
            std::vector<int> &readers = users[at(operand)];
            if (readers.empty() || readers.back() != user) readers.push_back(user);
        }
    }
    return users;
}

std::vector<bool> transitive_fanout(const Program &program, int num_inputs, int source) {
    std::vector<bool> depends(source_count(program, num_inputs), false);
    depends[at(source)] = true;
    // Instructions only read earlier sources, so nothing before `source` can depend on it.
    const std::size_t first = source <= num_inputs ? 0 : at(temp_index_from_source(source, num_inputs)) + 1;
    for (std::size_t idx = first; idx < program.instrs.size(); ++idx) {
        const Operands sources = operands(program.instrs[idx]);
        if (std::ranges::any_of(sources, [&](int operand) { return depends[at(operand)]; })) {
            depends[at(temp_source(static_cast<int>(idx), num_inputs))] = true;
        }
    }
    return depends;
}

int independent_instruction_pairs(const Program &program, int num_inputs) {
    const std::size_t length = program.instrs.size();
    std::vector<boost::dynamic_bitset<>> fan_in(length, boost::dynamic_bitset<>(length));
    int independent = 0;
    for (std::size_t idx = 0; idx < length; ++idx) {
        for (const int source : operands(program.instrs[idx])) {
            if (!is_temp_source(source, num_inputs, static_cast<int>(length))) continue;
            const auto dependency = at(temp_index_from_source(source, num_inputs));
            fan_in[idx].set(dependency);
            fan_in[idx] |= fan_in[dependency];
        }
        independent += static_cast<int>(idx - fan_in[idx].count());
    }
    return independent;
}

double node_value_entropy(const Program &program, const PackedExamples &packed) {
    const std::size_t sample_count = program.instrs.size() * static_cast<std::size_t>(packed.width);
    if (sample_count == 0) return 0.0;

    const std::vector<PackedMask> values = evaluate_all_sources(program, packed.input_masks, all_ones(packed.width));
    std::size_t true_count = 0;
    for (std::size_t source = packed.input_masks.size() + 1; source < values.size(); ++source) {
        true_count += values[source].count();
    }
    double entropy = 0.0;
    for (const std::size_t count : {sample_count - true_count, true_count}) {
        if (count == 0) continue;
        const double probability = static_cast<double>(count) / static_cast<double>(sample_count);
        entropy -= probability * std::log2(probability);
    }
    return entropy;
}

PackedMask observability_mask(const Program &program, const PackedExamples &packed,
                              std::span<const PackedMask> values, int source) {
    const int num_inputs = static_cast<int>(packed.input_masks.size());
    // Re-simulate with `source` complemented, tracking only the sources whose value actually changes.
    std::vector<PackedMask> flipped(values.size());
    std::vector<bool> changed(values.size(), false);
    flipped[at(source)] = ~values[at(source)];
    changed[at(source)] = true;
    const auto value = [&](int operand) -> const PackedMask & {
        return changed[at(operand)] ? flipped[at(operand)] : values[at(operand)];
    };

    const std::size_t first = source <= num_inputs ? 0 : at(temp_index_from_source(source, num_inputs)) + 1;
    for (std::size_t idx = first; idx < program.instrs.size(); ++idx) {
        const Instruction &instr = program.instrs[idx];
        if (std::ranges::none_of(operands(instr), [&](int operand) { return changed[at(operand)]; })) continue;
        const auto target = at(temp_source(static_cast<int>(idx), num_inputs));
        PackedMask updated = apply_instruction_mask(instr, value(instr.s1), value(instr.s2), value(instr.s3));
        if (updated == values[target]) continue;
        flipped[target] = std::move(updated);
        changed[target] = true;
    }

    PackedMask observable(packed.width);
    for (std::size_t out_idx = 0; out_idx < program.outputs.size(); ++out_idx) {
        const auto output = at(program.outputs[out_idx]);
        if (!changed[output]) continue;
        observable |= (flipped[output] ^ values[output]) & ~packed.output_dont_care_masks[out_idx];
    }
    return observable;
}
