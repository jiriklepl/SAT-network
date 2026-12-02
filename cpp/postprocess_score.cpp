#include "postprocess_internal.hpp"

#include "analysis.hpp"
#include "postprocess.hpp"
#include "program.hpp"

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <array>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

std::span<const PostProcessScoreMetricInfo> post_process_score_metrics() {
    using enum PostProcessScoreMetric;
    static constexpr auto metrics = std::to_array<PostProcessScoreMetricInfo>({
        {ProgramLength, "program-length"},
        {OutputDepth, "output-depth"},
        {MaxOutputDepth, "max-output-depth"},
        {SumOutputDepth, "sum-output-depth"},
        {TotalNodeDepth, "total-node-depth"},
        {TotalTreeSize, "total-tree-size"},
        {OperatorCost, "operator-cost"},
        {XorCount, "xor-count"},
        {OutputConeSize, "output-cone-size"},
        {MaxOutputConeSize, "max-output-cone-size"},
        {SumOutputConeSize, "sum-output-cone-size"},
        {Fanout, "fanout"},
        {MaxFanout, "max-fanout"},
        {SumFanout, "sum-fanout"},
        {OneFanoutCount, "one-fanout-count"},
        {IndependentPairs, "independent-pairs"},
        {Entropy, "entropy"},
        {Random, "random"},
    });
    return metrics;
}

PostProcessScoreMetric post_process_score_metric_by_name(std::string_view name) {
    for (const PostProcessScoreMetricInfo &info : post_process_score_metrics()) {
        if (info.name == name) return info.metric;
    }
    throw std::runtime_error(std::format("unsupported post-process score metric: {}", name));
}

std::string_view post_process_score_metric_name(PostProcessScoreMetric metric) {
    for (const PostProcessScoreMetricInfo &info : post_process_score_metrics()) {
        if (info.metric == metric) return info.name;
    }
    throw std::logic_error("post-process score metric is missing from the metric table");
}

bool operator<(const ProgramScore &left, const ProgramScore &right) {
    return std::tie(left.parts, left.outputs, left.instr_key) < std::tie(right.parts, right.outputs, right.instr_key);
}

namespace {

using MetricValue = std::vector<double>;

MetricValue scalar(double value) {
    return {value};
}

MetricValue profile(std::span<const int> values) {
    return {values.begin(), values.end()};
}

double max_of(std::span<const int> values) {
    return values.empty() ? 0.0 : static_cast<double>(*std::ranges::max_element(values));
}

double sum_of(std::span<const int> values) {
    return static_cast<double>(std::reduce(values.begin(), values.end(), std::int64_t{0}));
}

double xor_count(const Program &program) {
    return static_cast<double>(
        std::ranges::count_if(program.instrs, [](const Instruction &instr) { return instr.op == kOpXor; }));
}

double operator_cost(const Program &program) {
    double total = 0.0;
    for (const Instruction &instr : program.instrs) {
        total += instr.op == kOpXor ? kXorOperatorCost : kDefaultOperatorCost;
    }
    return total;
}

// A reproducible pseudo-random value in [0, 1) that depends only on the program and the seed: the top bits of the
// hash, as many as a double holds exactly.
double deterministic_random_score(const Program &program, unsigned random_seed) {
    constexpr int hash_bits = std::numeric_limits<std::uint64_t>::digits;
    constexpr int mantissa_bits = std::numeric_limits<double>::digits;
    const std::uint64_t hash = stable_hash(random_seed, program_key(program));
    return static_cast<double>(hash >> (hash_bits - mantissa_bits)) /
           static_cast<double>(std::uint64_t{1} << mantissa_bits);
}

}  // namespace

ProgramScore score_program(const Program &program, int num_inputs, const PackedExamples &packed,
                           const PostProcessScorePhase &phase, unsigned random_seed) {
    const auto first_temp = static_cast<std::ptrdiff_t>(num_inputs) + 1;
    std::optional<std::vector<int>> cached_depths;
    std::optional<std::vector<int>> cached_output_depths;
    std::optional<std::vector<int>> cached_cone_sizes;
    std::optional<std::vector<int>> cached_fanouts;

    const auto depths = [&]() -> const std::vector<int> & {
        if (!cached_depths.has_value()) cached_depths = source_depths(program, num_inputs);
        return *cached_depths;
    };
    const auto output_depths = [&]() -> const std::vector<int> & {
        if (!cached_output_depths.has_value()) {
            cached_output_depths.emplace();
            for (const int output : program.outputs) {
                cached_output_depths->push_back(depths()[static_cast<std::size_t>(output)]);
            }
        }
        return *cached_output_depths;
    };
    const auto cone_sizes = [&]() -> const std::vector<int> & {
        if (!cached_cone_sizes.has_value()) cached_cone_sizes = output_cone_sizes(program, num_inputs);
        return *cached_cone_sizes;
    };
    const auto fanouts = [&]() -> const std::vector<int> & {
        if (!cached_fanouts.has_value()) cached_fanouts = instruction_fanouts(program, num_inputs);
        return *cached_fanouts;
    };

    const auto evaluate = [&](PostProcessScoreMetric metric) -> MetricValue {
        switch (metric) {
        case PostProcessScoreMetric::ProgramLength:
            return scalar(static_cast<double>(program.instrs.size()));
        case PostProcessScoreMetric::OutputDepth:
            return profile(output_depths());
        case PostProcessScoreMetric::MaxOutputDepth:
            return scalar(max_of(output_depths()));
        case PostProcessScoreMetric::SumOutputDepth:
            return scalar(sum_of(output_depths()));
        case PostProcessScoreMetric::TotalNodeDepth:
            return scalar(sum_of(std::span(depths()).subspan(static_cast<std::size_t>(first_temp))));
        case PostProcessScoreMetric::TotalTreeSize: {
            const std::vector<double> sizes = source_tree_sizes(program, num_inputs);
            return scalar(std::reduce(sizes.begin() + first_temp, sizes.end(), 0.0));
        }
        case PostProcessScoreMetric::OperatorCost:
            return scalar(operator_cost(program));
        case PostProcessScoreMetric::XorCount:
            return scalar(xor_count(program));
        case PostProcessScoreMetric::OutputConeSize:
            return profile(cone_sizes());
        case PostProcessScoreMetric::MaxOutputConeSize:
            return scalar(max_of(cone_sizes()));
        case PostProcessScoreMetric::SumOutputConeSize:
            return scalar(sum_of(cone_sizes()));
        case PostProcessScoreMetric::Fanout: {
            // Instructions have no identity that survives rewriting, so the profile is compared from the largest
            // fanout down. This refines `max-fanout`.
            MetricValue sorted = profile(fanouts());
            std::ranges::sort(sorted, std::greater{});
            return sorted;
        }
        case PostProcessScoreMetric::MaxFanout:
            return scalar(max_of(fanouts()));
        case PostProcessScoreMetric::SumFanout:
            return scalar(sum_of(fanouts()));
        case PostProcessScoreMetric::OneFanoutCount:
            return scalar(static_cast<double>(std::ranges::count(fanouts(), 1)));
        case PostProcessScoreMetric::IndependentPairs:
            return scalar(static_cast<double>(independent_instruction_pairs(program, num_inputs)));
        case PostProcessScoreMetric::Entropy:
            return scalar(node_value_entropy(program, packed));
        case PostProcessScoreMetric::Random:
            return scalar(deterministic_random_score(program, random_seed));
        }
        throw std::logic_error("unsupported post-process score metric");
    };

    ProgramScore score;
    score.parts.reserve(phase.size());
    for (const PostProcessScoreMetricSpec &spec : phase) {
        MetricValue value = evaluate(spec.metric);
        if (spec.descending) {
            for (double &component : value) component = -component;
        }
        score.parts.push_back(std::move(value));
    }
    score.outputs = program.outputs;
    score.instr_key.reserve(program.instrs.size() * 3);
    for (const Instruction &instr : program.instrs) {
        score.instr_key.insert(score.instr_key.end(), {instr.op, instr.s1, instr.s2});
        if (instr.op == kOpLut) score.instr_key.insert(score.instr_key.end(), {instr.s3, instr.table});
    }
    return score;
}
