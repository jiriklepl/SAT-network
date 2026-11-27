#include "postprocess.hpp"

#include "datasets.hpp"
#include "postprocess_internal.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

PostProcessOptions enabled_options() {
    return {.enabled = true};
}

std::vector<Example> identity_examples() {
    return {
        {{false}, {false}},
        {{true}, {true}},
    };
}

std::vector<Example> xor_examples() {
    return {
        {{false, false}, {false}},
        {{false, true}, {true}},
        {{true, false}, {true}},
        {{true, true}, {false}},
    };
}

void require_equivalent(const Program &program, std::span<const Example> examples, int num_inputs, int num_outputs) {
    REQUIRE(verify_program(program, examples, num_inputs, num_outputs).empty());
}

void require_canonical(const Program &program, int num_inputs) {
    REQUIRE(program_key(canonicalize_program(program, num_inputs)) == program_key(program));
    for (const Instruction &instr : program.instrs) {
        REQUIRE(instr.s1 <= instr.s2);
    }
    for (std::size_t idx = 1; idx < program.instrs.size(); ++idx) {
        const Instruction &prev = program.instrs[idx - 1];
        const Instruction &curr = program.instrs[idx];
        REQUIRE(std::make_tuple(prev.s2, prev.s1, op_rank(prev.op)) <
                std::make_tuple(curr.s2, curr.s1, op_rank(curr.op)));
    }
}

std::vector<Example> all_examples(int num_inputs, bool (*output_fn)(const std::vector<int> &)) {
    std::vector<Example> examples;
    const std::size_t count = std::size_t{1} << static_cast<unsigned>(num_inputs);
    examples.reserve(count);
    for (std::size_t bits = 0; bits < count; ++bits) {
        std::vector<int> inputs(static_cast<std::size_t>(num_inputs), 0);
        for (int input_idx = 0; input_idx < num_inputs; ++input_idx) {
            inputs[static_cast<std::size_t>(input_idx)] =
                static_cast<int>((bits >> static_cast<unsigned>(input_idx)) & 1U);
        }
        Example example;
        for (const int input : inputs) {
            example.push_input(input != 0);
        }
        example.push_output(output_fn(inputs));
        examples.push_back(std::move(example));
    }
    return examples;
}

// Runs single generators on a base program, the way the beam search does for each of its states.
struct GeneratorHarness {
    int num_inputs;
    int num_outputs;
    std::vector<Example> examples;
    PostProcessOptions options = enabled_options();
    ProfileData profile;
    ResynthesisCache resynthesis_cache;

    GeneratorHarness(int inputs, int outputs) : num_inputs(inputs), num_outputs(outputs) {}

    std::vector<Program> run(PostProcessGenerator id, void (*generate)(GeneratorContext &, GeneratorRun &),
                             const Program &program) {
        const PackedExamples packed = pack_examples(examples, num_inputs, num_outputs);
        const Program base = canonicalize_program(program, num_inputs);
        require_equivalent(base, examples, num_inputs, num_outputs);
        const std::string base_key = program_key(base);
        BaseSimulation simulation(base, packed);
        std::set<std::string> seen;
        GeneratorContext context{
            .base = base,
            .base_key = base_key,
            .num_inputs = num_inputs,
            .num_outputs = num_outputs,
            .options = options,
            .profile = &profile,
            .simulation = simulation,
            .seen = seen,
            .resynthesis_cache = resynthesis_cache,
        };
        GeneratorRun generator_run(context, id);
        generate(context, generator_run);
        std::vector<Program> candidates = generator_run.take_candidates();
        for (const Program &candidate : candidates) {
            require_equivalent(candidate, examples, num_inputs, num_outputs);
            require_canonical(candidate, num_inputs);
        }
        return candidates;
    }
};

std::size_t shortest_length(const std::vector<Program> &candidates) {
    REQUIRE_FALSE(candidates.empty());
    return std::ranges::min_element(candidates, {}, [](const Program &program) { return program.instrs.size(); })
        ->instrs.size();
}

bool contains_program(const std::vector<Program> &candidates, const Program &expected) {
    return std::ranges::any_of(candidates,
                               [&](const Program &program) { return program_key(program) == program_key(expected); });
}

}  // namespace

TEST_CASE("canonicalization orders operands and structurally sorts ready instructions") {
    const Program program{
        {Instruction{kOpOr, 2, 1}, Instruction{kOpAnd, 2, 1}, Instruction{kOpXor, 3, 4}},
        {5},
    };
    const Program canonical = canonicalize_program(program, 2);
    REQUIRE(canonical.instrs.size() == 3);
    REQUIRE(canonical.instrs[0].op == kOpAnd);
    REQUIRE(canonical.instrs[0].s1 == 1);
    REQUIRE(canonical.instrs[0].s2 == 2);
    REQUIRE(canonical.instrs[1].op == kOpOr);
    REQUIRE(canonical.instrs[1].s1 == 1);
    REQUIRE(canonical.instrs[1].s2 == 2);
    REQUIRE(canonical.instrs[2].op == kOpXor);
    REQUIRE(canonical.instrs[2].s1 == 3);
    REQUIRE(canonical.instrs[2].s2 == 4);
    REQUIRE(canonical.outputs == std::vector<int>{5});
    require_canonical(canonical, 2);
}

TEST_CASE("canonicalization merges duplicate reachable instructions") {
    const Program program{
        {Instruction{kOpAnd, 2, 1}, Instruction{kOpAnd, 1, 2}},
        {3, 4},
    };
    const Program canonical = canonicalize_program(program, 2);
    REQUIRE(canonical.instrs.size() == 1);
    REQUIRE(canonical.instrs[0].op == kOpAnd);
    REQUIRE(canonical.instrs[0].s1 == 1);
    REQUIRE(canonical.instrs[0].s2 == 2);
    REQUIRE(canonical.outputs == std::vector<int>{3, 3});
    require_canonical(canonical, 2);
}

TEST_CASE("post-process canonicalizes result without requiring a score improvement") {
    const Program program{
        {Instruction{kOpOr, 2, 1}, Instruction{kOpAnd, 2, 1}, Instruction{kOpXor, 3, 4}},
        {5},
    };
    std::vector<Example> examples =
        all_examples(2, [](const std::vector<int> &inputs) { return (inputs[0] != 0) != (inputs[1] != 0); });
    PostProcessOptions options = enabled_options();
    options.score_phases = {{{PostProcessScoreMetric::ProgramLength, false}}};
    const Program processed = post_process_program(program, examples, 2, 1, options);
    require_equivalent(processed, examples, 2, 1);
    require_canonical(processed, 2);
}

TEST_CASE("post-process score metrics compute expected structural values") {
    std::vector<Example> examples = {
        {{false, false}, {false}},
        {{true, false}, {true}},
        {{false, true}, {false}},
        {{true, true}, {false}},
    };
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpXor, 3, 1}}, {4}};
    const PackedExamples packed = pack_examples(examples, 2, 1);
    const PostProcessScorePhase phase{
        {.metric = PostProcessScoreMetric::ProgramLength, .descending = false},
        {.metric = PostProcessScoreMetric::OutputDepth, .descending = false},
        {.metric = PostProcessScoreMetric::MaxOutputDepth, .descending = false},
        {.metric = PostProcessScoreMetric::SumOutputDepth, .descending = false},
        {.metric = PostProcessScoreMetric::TotalNodeDepth, .descending = false},
        {.metric = PostProcessScoreMetric::TotalTreeSize, .descending = false},
        {.metric = PostProcessScoreMetric::OperatorCost, .descending = false},
        {.metric = PostProcessScoreMetric::XorCount, .descending = false},
        {.metric = PostProcessScoreMetric::OutputConeSize, .descending = false},
        {.metric = PostProcessScoreMetric::MaxOutputConeSize, .descending = false},
        {.metric = PostProcessScoreMetric::SumOutputConeSize, .descending = false},
        {.metric = PostProcessScoreMetric::Fanout, .descending = false},
        {.metric = PostProcessScoreMetric::MaxFanout, .descending = false},
        {.metric = PostProcessScoreMetric::SumFanout, .descending = false},
        {.metric = PostProcessScoreMetric::OneFanoutCount, .descending = false},
        {.metric = PostProcessScoreMetric::IndependentPairs, .descending = false},
        {.metric = PostProcessScoreMetric::Entropy, .descending = false},
    };
    const ProgramScore score = score_program(program, 2, packed, phase, 0);
    REQUIRE(score.parts.size() == phase.size());
    const auto scalar = [&](std::size_t idx) {
        REQUIRE(score.parts[idx].size() == 1);
        return score.parts[idx].front();
    };
    REQUIRE(scalar(0) == 2.0);                               // program-length
    REQUIRE(score.parts[1] == std::vector<double>{2.0});     // output-depth
    REQUIRE(scalar(2) == 2.0);                               // max-output-depth
    REQUIRE(scalar(3) == 2.0);                               // sum-output-depth
    REQUIRE(scalar(4) == 3.0);                               // total-node-depth
    REQUIRE(scalar(5) == 3.0);                               // total-tree-size
    REQUIRE(scalar(6) == 3.0);                               // operator-cost
    REQUIRE(scalar(7) == 1.0);                               // xor-count
    REQUIRE(score.parts[8] == std::vector<double>{2.0});     // output-cone-size
    REQUIRE(scalar(9) == 2.0);                               // max-output-cone-size
    REQUIRE(scalar(10) == 2.0);                              // sum-output-cone-size
    REQUIRE(score.parts[11] == std::vector<double>{1.0, 1.0});  // fanout
    REQUIRE(scalar(12) == 1.0);                              // max-fanout
    REQUIRE(scalar(13) == 2.0);                              // sum-fanout
    REQUIRE(scalar(14) == 2.0);                              // one-fanout-count
    REQUIRE(scalar(15) == 0.0);                              // independent-pairs
    REQUIRE(std::abs(scalar(16) - 0.811278) < 0.0001);       // entropy
}

TEST_CASE("post-process score metric table round-trips every metric name") {
    REQUIRE(post_process_score_metrics().size() == 18);
    for (const PostProcessScoreMetricInfo &info : post_process_score_metrics()) {
        REQUIRE(post_process_score_metric_by_name(info.name) == info.metric);
        REQUIRE(post_process_score_metric_name(info.metric) == info.name);
    }
    REQUIRE_THROWS_AS(post_process_score_metric_by_name("not-a-metric"), std::runtime_error);
}

TEST_CASE("post-process score keeps profile metrics from shifting later metrics") {
    const std::vector<Example> examples = identity_examples();
    const PackedExamples packed = pack_examples(examples, 1, 1);
    // The longer program has the smaller fanout profile, so it must win before program-length is consulted.
    const Program short_program{{Instruction{kOpAnd, 1, 1}, Instruction{kOpAnd, 2, 2}}, {3}};
    const Program long_program{
        {Instruction{kOpAnd, kSourceConstantOne, 1}, Instruction{kOpAnd, kSourceConstantOne, 2},
         Instruction{kOpAnd, kSourceConstantOne, 3}},
        {4},
    };
    const PostProcessScorePhase phase{
        {.metric = PostProcessScoreMetric::Fanout, .descending = false},
        {.metric = PostProcessScoreMetric::ProgramLength, .descending = false},
    };
    const ProgramScore short_score = score_program(short_program, 1, packed, phase, 0);
    const ProgramScore long_score = score_program(long_program, 1, packed, phase, 0);
    REQUIRE(short_score.parts[0] == std::vector<double>{2.0, 1.0});
    REQUIRE(long_score.parts[0] == std::vector<double>{1.0, 1.0, 1.0});
    REQUIRE(long_score < short_score);
    REQUIRE(short_score.parts[1] == std::vector<double>{2.0});
    REQUIRE(long_score.parts[1] == std::vector<double>{3.0});
}

TEST_CASE("post-process score fanout profile is independent of instruction order") {
    const std::vector<Example> examples = xor_examples();
    const PackedExamples packed = pack_examples(examples, 2, 1);
    // The same DAG with its two independent leading instructions swapped.
    const Program first{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 1, 2}, Instruction{kOpXor, 3, 3},
                         Instruction{kOpXor, 4, 5}}, {6}};
    const Program second{{Instruction{kOpOr, 1, 2}, Instruction{kOpAnd, 1, 2}, Instruction{kOpXor, 4, 4},
                          Instruction{kOpXor, 3, 5}}, {6}};
    const PostProcessScorePhase phase{{.metric = PostProcessScoreMetric::Fanout, .descending = false}};
    REQUIRE(score_program(first, 2, packed, phase, 0).parts == score_program(second, 2, packed, phase, 0).parts);
    REQUIRE(score_program(first, 2, packed, phase, 0).parts[0] == std::vector<double>{2.0, 1.0, 1.0, 1.0});
}

TEST_CASE("post-process score counts independent instruction pairs accurately") {
    const Program prog{
        {
            Instruction{kOpAnd, 1, 2},
            Instruction{kOpOr, 1, 2},
            Instruction{kOpXor, 3, 1},
            Instruction{kOpAnd, 4, 5},
        },
        {6},
    };
    const std::vector<Example> examples = {
        {{false, false}, {false}},
        {{true, true}, {true}},
    };
    const PackedExamples packed = pack_examples(examples, 2, 1);
    const PostProcessScorePhase phase{{PostProcessScoreMetric::IndependentPairs, false}};
    ProgramScore score = score_program(prog, 2, packed, phase, 0);
    REQUIRE(score.parts == std::vector<std::vector<double>>{{2.0}});
}

TEST_CASE("post-process score descending metrics reverse ordering") {
    const std::vector<Example> examples = identity_examples();
    const PackedExamples packed = pack_examples(examples, 1, 1);
    const Program short_program{{Instruction{kOpAnd, kSourceConstantOne, 1}}, {2}};
    const Program long_program{{Instruction{kOpAnd, kSourceConstantOne, 1}, Instruction{kOpOr, 2, 1}}, {3}};
    const PostProcessScorePhase phase{{PostProcessScoreMetric::ProgramLength, true}};
    REQUIRE(score_program(long_program, 1, packed, phase, 0) < score_program(short_program, 1, packed, phase, 0));
}

TEST_CASE("post-process score random metric is seed deterministic") {
    const std::vector<Example> examples = identity_examples();
    const PackedExamples packed = pack_examples(examples, 1, 1);
    const Program program{{Instruction{kOpAnd, kSourceConstantOne, 1}}, {2}};
    const PostProcessScorePhase phase{{PostProcessScoreMetric::Random, false}};
    REQUIRE(score_program(program, 1, packed, phase, 17).parts == score_program(program, 1, packed, phase, 17).parts);
    REQUIRE(score_program(program, 1, packed, phase, 17).parts != score_program(program, 1, packed, phase, 18).parts);
}

TEST_CASE("post-process score phases can accept improvement from a later phase") {
    const Program program{{Instruction{kOpAnd, kSourceConstantOne, 1}}, {2}};
    PostProcessOptions options = enabled_options();
    options.score_phases = {
        {{PostProcessScoreMetric::ProgramLength, true}},
        {{PostProcessScoreMetric::ProgramLength, false}},
    };
    const Program simplified = post_process_program(program, identity_examples(), 1, 1, options);
    REQUIRE(simplified.instrs.empty());
    REQUIRE(simplified.outputs == std::vector<int>{1});
}

TEST_CASE("post-process leaves an already minimal correct program equivalent") {
    const Program program{{Instruction{kOpXor, 1, 2}}, {3}};
    const Program simplified = post_process_program(program, xor_examples(), 2, 1, enabled_options());
    REQUIRE(simplified.instrs.size() == 1);
    REQUIRE(simplified.outputs == std::vector<int>{3});
    require_equivalent(simplified, xor_examples(), 2, 1);
}

TEST_CASE("post-process removes unused instructions") {
    const Program program{{Instruction{kOpXor, 1, 2}, Instruction{kOpAnd, 1, 2}}, {3}};
    const Program simplified = post_process_program(program, xor_examples(), 2, 1, enabled_options());
    REQUIRE(simplified.instrs.size() == 1);
    REQUIRE(simplified.outputs == std::vector<int>{3});
    require_equivalent(simplified, xor_examples(), 2, 1);
}

TEST_CASE("post-process simplifies output selectors under don't-cares") {
    std::vector<Example> examples = {
        {{false}, {std::nullopt}},
        {{true}, {true}},
    };
    const Program program{{Instruction{kOpOr, kSourceConstantOne, 1}}, {2}};
    const Program simplified = post_process_program(program, examples, 1, 1, enabled_options());
    REQUIRE(simplified.instrs.empty());
    REQUIRE(simplified.outputs == std::vector<int>{0});
    require_equivalent(simplified, examples, 1, 1);
}

TEST_CASE("post-process applies algebraic identities and annihilators") {
    const Program and_identity{{Instruction{kOpAnd, kSourceConstantOne, 1}}, {2}};
    const Program simplified_and = post_process_program(and_identity, identity_examples(), 1, 1, enabled_options());
    REQUIRE(simplified_and.instrs.empty());
    REQUIRE(simplified_and.outputs == std::vector<int>{1});

    const Program false_source{{Instruction{kOpXor, 1, 1}, Instruction{kOpOr, 1, 2}}, {3}};
    const Program simplified_or = post_process_program(false_source, identity_examples(), 1, 1, enabled_options());
    REQUIRE(simplified_or.instrs.empty());
    REQUIRE(simplified_or.outputs == std::vector<int>{1});

    const Program xor_self{{Instruction{kOpXor, 1, 1}, Instruction{kOpXor, 2, 2}}, {3}};
    std::vector<Example> false_examples = {
        {{false}, {false}},
        {{true}, {false}},
    };
    const Program simplified_xor = post_process_program(xor_self, false_examples, 1, 1, enabled_options());
    REQUIRE(simplified_xor.instrs.size() <= 1);
    require_equivalent(simplified_xor, false_examples, 1, 1);
}

TEST_CASE("post-process applies absorption and XOR cancellation") {
    const Program absorption{{Instruction{kOpOr, 1, 2}, Instruction{kOpAnd, 1, 3}}, {4}};
    std::vector<Example> first_input_examples = {
        {{false, false}, {false}},
        {{false, true}, {false}},
        {{true, false}, {true}},
        {{true, true}, {true}},
    };
    const Program simplified_absorption = post_process_program(absorption, first_input_examples, 2, 1, enabled_options());
    REQUIRE(simplified_absorption.instrs.empty());
    REQUIRE(simplified_absorption.outputs == std::vector<int>{1});

    const Program cancellation{{Instruction{kOpXor, 1, 2}, Instruction{kOpXor, 3, 2}}, {4}};
    const Program simplified_cancellation = post_process_program(cancellation, first_input_examples, 2, 1, enabled_options());
    REQUIRE(simplified_cancellation.instrs.empty());
    REQUIRE(simplified_cancellation.outputs == std::vector<int>{1});
}

TEST_CASE("post-process tie-breaking picks the earliest matching source") {
    std::vector<Example> examples = {
        {{false, false}, {false}},
        {{true, true}, {true}},
    };
    const Program program{{Instruction{kOpAnd, 1, 2}}, {3}};
    const Program simplified = post_process_program(program, examples, 2, 1, enabled_options());
    REQUIRE(simplified.instrs.empty());
    REQUIRE(simplified.outputs == std::vector<int>{1});
    require_equivalent(simplified, examples, 2, 1);
}

TEST_CASE("post-process local SAT resynthesis reduces a two-node window") {
    std::vector<Example> examples = {
        {{false, false, false}, {false}}, {{false, false, true}, {true}}, {{false, true, false}, {false}},
        {{false, true, true}, {true}},    {{true, false, true}, {true}},  {{true, true, false}, {true}},
        {{true, true, true}, {true}},
    };
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}}, {5}};
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 2;
    options.resynthesis_patience = 1;
    const Program simplified = post_process_program(program, examples, 3, 1, options);
    REQUIRE(simplified.instrs.size() == 1);
    require_equivalent(simplified, examples, 3, 1);
}

TEST_CASE("post-process XOR common cancellation removes duplicate nested XOR operand") {
    std::vector<Example> examples =
        all_examples(3, [](const std::vector<int> &inputs) { return (inputs[1] != 0) != (inputs[2] != 0); });
    const Program program{
        {Instruction{kOpXor, 1, 2}, Instruction{kOpXor, 1, 3}, Instruction{kOpXor, 4, 5}},
        {6},
    };
    const Program simplified = post_process_program(program, examples, 3, 1, enabled_options());
    REQUIRE(simplified.instrs.size() == 1);
    require_equivalent(simplified, examples, 3, 1);
}

TEST_CASE("post-process single-use bypass can remove an equivalent user") {
    std::vector<Example> examples = xor_examples();
    const Program program{
        {Instruction{kOpAnd, kSourceConstantOne, 1}, Instruction{kOpXor, 3, 2}, Instruction{kOpXor, 1, 2},
         Instruction{kOpOr, 4, 5}},
        {6},
    };
    const Program simplified = post_process_program(program, examples, 2, 1, enabled_options());
    REQUIRE(simplified.instrs.size() == 1);
    require_equivalent(simplified, examples, 2, 1);
}

TEST_CASE("post-process existing regroup can reuse an existing inner node") {
    std::vector<Example> examples = all_examples(
        3, [](const std::vector<int> &inputs) { return (inputs[0] != 0) || (inputs[1] != 0) || (inputs[2] != 0); });
    const Program program{
        {Instruction{kOpOr, 1, 2}, Instruction{kOpOr, 2, 3}, Instruction{kOpOr, 4, 3}},
        {6},
    };
    PostProcessOptions options = enabled_options();
    options.score_phases = {{{PostProcessScoreMetric::ProgramLength, false}}};
    const Program simplified = post_process_program(program, examples, 3, 1, options);
    REQUIRE(simplified.instrs.size() <= 2);
    require_equivalent(simplified, examples, 3, 1);
}

TEST_CASE("post-process equivalent operand swap rewrites to earlier equivalent source") {
    std::vector<Example> examples =
        all_examples(2, [](const std::vector<int> &inputs) { return (inputs[0] != 0) != (inputs[1] != 0); });
    const Program program{{Instruction{kOpAnd, kSourceConstantOne, 1}, Instruction{kOpXor, 3, 2}}, {4}};
    const Program simplified = post_process_program(program, examples, 2, 1, enabled_options());
    REQUIRE(simplified.instrs.size() == 1);
    require_equivalent(simplified, examples, 2, 1);
}

TEST_CASE("post-process replacement search respects finite and unlimited patience") {
    std::vector<Example> examples =
        all_examples(2, [](const std::vector<int> &inputs) { return (inputs[0] != 0) || (inputs[1] != 0); });
    const Program program{{Instruction{kOpOr, 1, 2}}, {3}};
    PostProcessOptions finite = enabled_options();
    finite.replace_patience = 1;
    finite.random_seed = 4;
    const Program finite_result = post_process_program(program, examples, 2, 1, finite);
    require_equivalent(finite_result, examples, 2, 1);

    PostProcessOptions unlimited = finite;
    unlimited.replace_patience = 0;
    const Program unlimited_result = post_process_program(program, examples, 2, 1, unlimited);
    require_equivalent(unlimited_result, examples, 2, 1);
}

TEST_CASE("post-process replacement search accepts output-preserving internal value changes") {
    std::vector<Example> examples = {
        {{false, false, false}, {false}},
        {{true, true, false}, {true}},
        {{true, false, true}, {true}},
        {{false, true, true}, {true}},
    };
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}}, {5}};
    PostProcessOptions options = enabled_options();
    options.replace_patience = 0;
    ProfileData profile;
    const Program simplified = post_process_program(program, examples, 3, 1, options, &profile);
    require_equivalent(simplified, examples, 3, 1);
    REQUIRE(profile.generator(PostProcessGenerator::Replacement).considered > 0);
    REQUIRE(profile.generator(PostProcessGenerator::Replacement).materialized > 0);
}

TEST_CASE("post-process candidate cap does not starve replacement search") {
    std::vector<Example> examples = {
        {{false, false, false}, {false}},
        {{true, true, false}, {true}},
        {{true, false, true}, {true}},
        {{false, true, true}, {true}},
    };
    const Program program{
        {Instruction{kOpAnd, kSourceConstantOne, 3}, Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 5, 4}},
        {6},
    };
    PostProcessOptions options = enabled_options();
    options.beam_candidates = 1;
    options.replace_patience = 0;
    ProfileData profile;
    const Program simplified = post_process_program(program, examples, 3, 1, options, &profile);
    require_equivalent(simplified, examples, 3, 1);
    REQUIRE(profile.generator(PostProcessGenerator::Substitution).materialized > 0);
    REQUIRE(profile.generator(PostProcessGenerator::Replacement).materialized > 0);
}

TEST_CASE("post-process replacement search is seed reproducible") {
    std::vector<Example> examples =
        all_examples(2, [](const std::vector<int> &inputs) { return (inputs[0] != 0) || (inputs[1] != 0); });
    const Program program{{Instruction{kOpOr, 1, 2}}, {3}};
    PostProcessOptions options = enabled_options();
    options.random_seed = 11;
    const Program first = post_process_program(program, examples, 2, 1, options);
    const Program second = post_process_program(program, examples, 2, 1, options);
    REQUIRE(program_key(first) == program_key(second));
    require_equivalent(first, examples, 2, 1);
}

TEST_CASE("post-process rejects invalid input programs with a logic error") {
    const Program invalid{{Instruction{kOpXor, 1, 4}}, {3}};
    REQUIRE_THROWS_AS(post_process_program(invalid, xor_examples(), 2, 1, enabled_options()), std::logic_error);
}

TEST_CASE("post-process local SAT resynthesis preserves multiple outputs") {
    std::vector<Example> examples = {
        {{false, false, false}, {false, false}}, {{false, false, true}, {false, true}},
        {{false, true, false}, {false, false}},  {{false, true, true}, {false, true}},
        {{true, false, true}, {false, true}},    {{true, true, false}, {true, true}},
        {{true, true, true}, {true, true}},
    };
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}}, {4, 5}};
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 2;
    options.resynthesis_patience = 0;
    const Program simplified = post_process_program(program, examples, 3, 2, options);
    require_equivalent(simplified, examples, 3, 2);
}

TEST_CASE("post-process local SAT resynthesis remains correct with don't-care outputs and timeout") {
    std::vector<Example> examples = {
        {{false, false, false}, {false}}, {{false, false, true}, {true}},         {{false, true, false}, {false}},
        {{false, true, true}, {true}},    {{true, false, false}, {std::nullopt}}, {{true, false, true}, {true}},
        {{true, true, false}, {true}},    {{true, true, true}, {true}},
    };
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}}, {5}};
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 2;
    options.resynthesis_patience = 1;
    options.generator_timeout_seconds = 0.001;
    const Program simplified = post_process_program(program, examples, 3, 1, options);
    require_equivalent(simplified, examples, 3, 1);

    options.generator_timeout_seconds = 0.0;
    const Program other_simplified = post_process_program(program, examples, 3, 1, options);
    require_equivalent(other_simplified, examples, 3, 1);
}

TEST_CASE("post-process local SAT resynthesis keeps later users source-valid") {
    std::vector<Example> examples = {
        {{false, false, false, false}, {false}}, {{false, false, true, false}, {true}},
        {{false, true, true, true}, {false}},    {{true, false, true, true}, {false}},
        {{true, true, false, false}, {true}},    {{true, true, true, false}, {true}},
    };
    const Program program{
        {Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 3, 5}, Instruction{kOpXor, 6, 4}},
        {7},
    };
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 2;
    options.resynthesis_patience = 0;
    const Program simplified = post_process_program(program, examples, 4, 1, options);
    require_equivalent(simplified, examples, 4, 1);
}

TEST_CASE("post-process local SAT resynthesis materializes fresh temps before surviving users") {
    std::vector<Example> examples = {
        {{false, false, false, false}, {false}}, {{false, false, true, false}, {true}},
        {{false, true, false, true}, {true}},    {{true, false, true, true}, {false}},
        {{true, true, false, false}, {true}},    {{true, true, true, false}, {true}},
        {{true, true, true, true}, {false}},
    };
    const Program program{
        {Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 5, 3}, Instruction{kOpOr, 6, 3}, Instruction{kOpXor, 7, 4}},
        {8},
    };
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 3;
    options.resynthesis_patience = 0;
    const Program simplified = post_process_program(program, examples, 4, 1, options);
    REQUIRE(simplified.instrs.size() <= 3);
    require_equivalent(simplified, examples, 4, 1);
}

TEST_CASE("post-process local SAT resynthesis preserves mixed window outputs") {
    std::vector<Example> examples = {
        {{false, false, false, false}, {false, false}}, {{false, false, true, false}, {true, true}},
        {{false, true, false, true}, {false, true}},    {{true, false, true, true}, {true, false}},
        {{true, true, false, false}, {true, true}},     {{true, true, true, true}, {true, false}},
    };
    const Program program{
        {Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 5, 3}, Instruction{kOpOr, 6, 3}, Instruction{kOpXor, 7, 4}},
        {6, 8},
    };
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 2;
    options.resynthesis_patience = 0;
    const Program simplified = post_process_program(program, examples, 4, 2, options);
    REQUIRE(simplified.instrs.size() <= 3);
    require_equivalent(simplified, examples, 4, 2);
}

TEST_CASE("post-process local SAT resynthesis handles more than one mask word") {
    std::vector<Example> examples = all_examples(7, [](const std::vector<int> &inputs) {
        return (((inputs[0] != 0) && (inputs[1] != 0)) || (inputs[2] != 0)) != (inputs[3] != 0);
    });
    const Program program{
        {Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 8, 3}, Instruction{kOpOr, 9, 3}, Instruction{kOpXor, 10, 4}},
        {11},
    };
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 3;
    options.resynthesis_patience = 0;
    const Program simplified = post_process_program(program, examples, 7, 1, options);
    REQUIRE(simplified.instrs.size() <= 3);
    require_equivalent(simplified, examples, 7, 1);
}

TEST_CASE("post-process local SAT resynthesis updates profile counters") {
    std::vector<Example> examples = {
        {{false, false, false}, {false}}, {{false, false, true}, {true}}, {{false, true, false}, {false}},
        {{false, true, true}, {true}},    {{true, false, true}, {true}},  {{true, true, false}, {true}},
        {{true, true, true}, {true}},
    };
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}}, {5}};
    PostProcessOptions options = enabled_options();
    options.resynthesis_maxnodes = 2;
    options.resynthesis_patience = 1;
    ProfileData profile;
    const Program simplified = post_process_program(program, examples, 3, 1, options, &profile);
    require_equivalent(simplified, examples, 3, 1);
    for (const GeneratorProfile &generator : profile.post_processing_generators) {
        REQUIRE(generator.seconds >= 0.0);
        REQUIRE(generator.considered >= generator.materialized);
        REQUIRE(generator.materialized >= generator.accepted);
        REQUIRE(generator.invalid == 0);
        REQUIRE(generator.timeout_exits == 0);
    }
    const GeneratorProfile &resynthesis = profile.generator(PostProcessGenerator::Resynthesis);
    REQUIRE(resynthesis.considered > 0);
    REQUIRE(resynthesis.materialized > 0);
    REQUIRE(profile.post_processing_resynthesis_windows_sat > 0);
}

TEST_CASE("canonicalization accepts DAGs with sparse keys and forward references") {
    // XOR(a, b) keyed out of order: 9 reads 20, which reads the inputs.
    ProgramDag dag;
    dag.nodes[9] = Instruction{kOpXor, 20, 2};
    dag.nodes[20] = Instruction{kOpAnd, 2, 1};
    dag.nodes[7] = Instruction{kOpOr, 1, 2};  // unreachable
    dag.outputs = {9};
    const Program canonical = canonicalize_dag(dag, 2);
    REQUIRE(canonical.instrs.size() == 2);
    REQUIRE(canonical.instrs[0].op == kOpAnd);
    REQUIRE(canonical.instrs[1].op == kOpXor);
    REQUIRE(canonical.instrs[1].s1 == 2);
    REQUIRE(canonical.instrs[1].s2 == 3);
    REQUIRE(canonical.outputs == std::vector<int>{4});
    REQUIRE(fresh_source(dag, 2) == 21);

    ProgramDag cyclic;
    cyclic.nodes[3] = Instruction{kOpAnd, 1, 4};
    cyclic.nodes[4] = Instruction{kOpAnd, 1, 3};
    cyclic.outputs = {4};
    REQUIRE_THROWS_AS(canonicalize_dag(cyclic, 2), std::runtime_error);

    ProgramDag dangling;
    dangling.nodes[3] = Instruction{kOpAnd, 1, 5};
    dangling.outputs = {3};
    REQUIRE_THROWS_AS(canonicalize_dag(dangling, 2), std::runtime_error);
}

TEST_CASE("substitution generator merges sources that only differ where they are unobservable") {
    // T1 = XOR(I0, I1) is read only by AND(I0, T1), so it merely has to equal NOT I1 while I0 is true.
    const Program program{
        {Instruction{kOpXor, kSourceConstantOne, 2}, Instruction{kOpXor, 1, 2}, Instruction{kOpAnd, 1, 4}},
        {5, 3},
    };
    GeneratorHarness harness(2, 2);
    harness.examples = {
        {{false, false}, {false, true}},
        {{true, false}, {true, true}},
        {{false, true}, {false, false}},
        {{true, true}, {false, false}},
    };
    const std::vector<Program> candidates =
        harness.run(PostProcessGenerator::Substitution, generate_substitution_candidates, program);
    const Program merged{{Instruction{kOpXor, kSourceConstantOne, 2}, Instruction{kOpAnd, 1, 3}}, {4, 3}};
    REQUIRE(contains_program(candidates, merged));
}

TEST_CASE("substitution generator can keep the later of two equivalent sources") {
    // XOR(OR, AND) recomputes the XOR(I0, I1) that follows it; only rerouting to the later source frees three
    // instructions at once.
    const Program program{
        {Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 1, 2}, Instruction{kOpXor, 1, 2}, Instruction{kOpXor, 3, 4}},
        {6, 5},
    };
    GeneratorHarness harness(2, 2);
    harness.examples = {
        {{false, false}, {false, false}},
        {{true, false}, {true, true}},
        {{false, true}, {true, true}},
        {{true, true}, {false, false}},
    };
    const std::vector<Program> candidates =
        harness.run(PostProcessGenerator::Substitution, generate_substitution_candidates, program);
    REQUIRE(contains_program(candidates, Program{{Instruction{kOpXor, 1, 2}}, {3, 3}}));
}

TEST_CASE("replacement generator accepts gates that differ only where the instruction is unobservable") {
    // OUT = AND(I0, XOR(I0, I1)): while I0 is true the XOR equals NOT I1.
    const Program program{{Instruction{kOpXor, 1, 2}, Instruction{kOpAnd, 1, 3}}, {4}};
    GeneratorHarness harness(2, 1);
    harness.examples = {
        {{false, false}, {false}},
        {{true, false}, {true}},
        {{false, true}, {false}},
        {{true, true}, {false}},
    };
    harness.options.replace_patience = 0;
    const std::vector<Program> candidates =
        harness.run(PostProcessGenerator::Replacement, generate_replacement_candidates, program);
    const Program negated{{Instruction{kOpXor, kSourceConstantOne, 2}, Instruction{kOpAnd, 1, 3}}, {4}};
    REQUIRE(contains_program(candidates, negated));
    const GeneratorProfile &stats = harness.profile.generator(PostProcessGenerator::Replacement);
    REQUIRE(stats.considered > stats.materialized);
    REQUIRE(stats.materialized == stats.accepted);
}

TEST_CASE("replacement generator spells constant false as XOR of the constant with itself") {
    // The AND is false on every example, and no existing source is.
    const Program program{{Instruction{kOpXor, kSourceConstantOne, 1}, Instruction{kOpAnd, 1, 2}}, {3}};
    GeneratorHarness harness(1, 1);
    harness.examples = {{{false}, {false}}, {{true}, {false}}};
    harness.options.replace_patience = 0;
    const std::vector<Program> candidates =
        harness.run(PostProcessGenerator::Replacement, generate_replacement_candidates, program);
    const Program constant_false{{Instruction{kOpXor, kSourceConstantOne, kSourceConstantOne}}, {2}};
    REQUIRE(contains_program(candidates, constant_false));
}

TEST_CASE("resynthesis generator exploits observability don't-cares of single-output windows") {
    // T2 = I0 AND XNOR(I1, I2) needs three gates, but it is only observed while I1 is true, where it is I0 AND I2.
    const Program program{
        {Instruction{kOpXor, 2, 3}, Instruction{kOpXor, kSourceConstantOne, 4}, Instruction{kOpAnd, 1, 5},
         Instruction{kOpAnd, 2, 6}},
        {7},
    };
    GeneratorHarness harness(3, 1);
    harness.examples = all_examples(
        3, [](const std::vector<int> &inputs) { return inputs[0] != 0 && inputs[1] != 0 && inputs[2] != 0; });
    harness.options.resynthesis_maxnodes = 3;
    harness.options.resynthesis_patience = 0;
    const std::vector<Program> candidates =
        harness.run(PostProcessGenerator::Resynthesis, generate_resynthesis_candidates, program);
    REQUIRE(shortest_length(candidates) <= 3);
}

TEST_CASE("resynthesis generator exploits input patterns that never occur") {
    // The two-gate window OR(AND(I0, I1), I2) has three essential inputs in general, but here I0 always equals I1.
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 3, 4}}, {5}};
    GeneratorHarness harness(3, 1);
    harness.examples = {
        {{false, false, false}, {false}},
        {{false, false, true}, {true}},
        {{true, true, false}, {true}},
        {{true, true, true}, {true}},
    };
    harness.options.resynthesis_maxnodes = 2;
    const std::vector<Program> candidates =
        harness.run(PostProcessGenerator::Resynthesis, generate_resynthesis_candidates, program);
    REQUIRE(shortest_length(candidates) == 1);
    REQUIRE(harness.profile.post_processing_resynthesis_windows_pruned == 0);
}

TEST_CASE("resynthesis generator prunes windows by the gate-count lower bound without a solver query") {
    // AND(AND(I0, I1), I2) depends on three inputs, so it cannot shrink to one gate.
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpAnd, 3, 4}}, {5}};
    GeneratorHarness harness(3, 1);
    harness.examples = all_examples(
        3, [](const std::vector<int> &inputs) { return inputs[0] != 0 && inputs[1] != 0 && inputs[2] != 0; });
    harness.options.resynthesis_maxnodes = 2;
    REQUIRE(harness.run(PostProcessGenerator::Resynthesis, generate_resynthesis_candidates, program).empty());
    REQUIRE(harness.profile.generator(PostProcessGenerator::Resynthesis).considered == 1);
    REQUIRE(harness.profile.post_processing_resynthesis_windows_pruned == 1);
    REQUIRE(harness.resynthesis_cache.empty());
}

TEST_CASE("resynthesis generator caches window functions across base programs") {
    // XNOR needs two gates: the bound allows one, the solver refutes it, and the refutation is remembered.
    const Program program{{Instruction{kOpXor, 1, 2}, Instruction{kOpXor, kSourceConstantOne, 3}}, {4}};
    GeneratorHarness harness(2, 1);
    harness.examples =
        all_examples(2, [](const std::vector<int> &inputs) { return (inputs[0] != 0) == (inputs[1] != 0); });
    harness.options.resynthesis_maxnodes = 2;
    REQUIRE(harness.run(PostProcessGenerator::Resynthesis, generate_resynthesis_candidates, program).empty());
    REQUIRE(harness.profile.post_processing_resynthesis_windows_pruned == 0);
    REQUIRE(harness.profile.post_processing_resynthesis_windows_cached == 0);
    REQUIRE(harness.resynthesis_cache.size() == 1);
    REQUIRE_FALSE(harness.resynthesis_cache.begin()->second.has_value());

    REQUIRE(harness.run(PostProcessGenerator::Resynthesis, generate_resynthesis_candidates, program).empty());
    REQUIRE(harness.profile.post_processing_resynthesis_windows_cached == 1);
    REQUIRE(harness.resynthesis_cache.size() == 1);
}

TEST_CASE("generators respect the candidate cap") {
    // Few examples leave many output-preserving alternatives for both instructions.
    const Program program{{Instruction{kOpAnd, 1, 2}, Instruction{kOpOr, 4, 3}}, {5}};
    GeneratorHarness harness(3, 1);
    harness.examples = {
        {{false, false, false}, {false}},
        {{true, true, false}, {true}},
        {{true, false, true}, {true}},
        {{false, true, true}, {true}},
    };
    harness.options.replace_patience = 0;
    const std::size_t uncapped =
        harness.run(PostProcessGenerator::Replacement, generate_replacement_candidates, program).size();
    REQUIRE(uncapped > 2);
    harness.options.beam_candidates = 2;
    REQUIRE(harness.run(PostProcessGenerator::Replacement, generate_replacement_candidates, program).size() == 2);
}

TEST_CASE("post-process plateau rounds bound consecutive sideways steps") {
    // On these rows the output has several one-gate implementations (XOR(I0, I1), AND(I2, I3), OR(I4, I5), ...)
    // and none with zero gates, so every step is sideways.
    const std::vector<Example> examples = {
        {{false, false, false, true, false, false}, {false}},
        {{true, false, true, true, true, false}, {true}},
        {{false, true, true, true, false, true}, {true}},
        {{true, true, true, false, false, false}, {false}},
    };
    const Program program{{Instruction{kOpXor, 1, 2}}, {7}};
    const auto sideways_steps = [&](std::size_t plateau_rounds, std::size_t beam_rounds) {
        PostProcessOptions options = enabled_options();
        options.plateau_rounds = plateau_rounds;
        options.beam_rounds = beam_rounds;
        options.replace_patience = 0;
        ProfileData profile;
        const Program result = post_process_program(program, examples, 6, 1, options, &profile);
        REQUIRE(result.instrs.size() == 1);
        require_equivalent(result, examples, 6, 1);
        return profile.post_processing_candidates_verified;
    };
    REQUIRE(sideways_steps(1, 0) == 1);
    REQUIRE(sideways_steps(2, 0) == 2);
    const std::size_t exhaustive = sideways_steps(0, 0);
    REQUIRE(exhaustive >= 3);
    REQUIRE(sideways_steps(0, 2) == 2);
    REQUIRE(sideways_steps(100, 0) == exhaustive);
}
