#include "solver.hpp"

#include "datasets.hpp"
#include "encoding.hpp"
#include "logging.hpp"
#include "postprocess.hpp"
#include "profile.hpp"
#include "program.hpp"
#include "quantified_spec.hpp"
#include "symbolic_verifier.hpp"

#include <boost/dynamic_bitset.hpp>

#include <z3++.h>

#include <cstddef>

#include <algorithm>
#include <chrono>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// Number of sampled rows that post-processing simulates when the quantified domain is not unrolled.
constexpr std::size_t kPostProcessBasisSize = 4096;

constexpr std::string_view check_result_name(z3::check_result result) {
    if (result == z3::sat) return "sat";
    if (result == z3::unsat) return "unsat";
    return "unknown";
}

std::string encoding_summary(const EncodingOptions &encoding) {
    const auto flag = [](bool on) { return on ? "on" : "off"; };
    return std::format("encoding{{boolean={}, ordered={}, useful={}, balanced-select={}}}",
                       flag(encoding.encode_boolean), flag(encoding.force_ordered), flag(encoding.force_useful),
                       flag(encoding.balanced_select));
}

z3::check_result timed_check(z3::solver &solver, ProfileData *profile, const Logger *logger,
                             const std::string &context) {
    const auto start = Clock::now();
    const z3::check_result result = solver.check();
    const double seconds = elapsed_seconds(start);
    if (profile != nullptr) {
        profile->z3_solve_seconds += seconds;
        ++profile->solver_checks;
    }
    log(logger, log_level::kTrace, "{} solver check returned {} in {} seconds", context, check_result_name(result),
        seconds);
    return result;
}

Program timed_extract_program(z3::context &ctx, const z3::model &model, const ProgramSpec &spec, ProfileData *profile) {
    const auto start = Clock::now();
    Program program = extract_program(ctx, model, spec);
    if (profile != nullptr) {
        profile->model_extraction_seconds += elapsed_seconds(start);
        ++profile->model_extractions;
    }
    return program;
}

Program timed_post_process_program(const Program &program, std::span<const Example> examples, int num_inputs,
                                   int num_outputs, const PostProcessOptions &options, ProfileData *profile) {
    const auto start = Clock::now();
    Program processed = post_process_program(program, examples, num_inputs, num_outputs, options, profile);
    if (profile != nullptr) {
        profile->post_processing_seconds += elapsed_seconds(start);
        ++profile->post_processing_runs;
        profile->post_processing_input_instructions += program.instrs.size();
        profile->post_processing_output_instructions += processed.instrs.size();
    }
    return processed;
}

std::vector<std::size_t> timed_verify_program(const Program &program, std::span<const Example> examples, int num_inputs,
                                              int num_outputs, ProfileData *profile) {
    const auto start = Clock::now();
    std::vector<std::size_t> mismatches = verify_program(program, examples, num_inputs, num_outputs);
    if (profile != nullptr) {
        profile->packed_verification_seconds += elapsed_seconds(start);
        profile->verification_examples += examples.size();
    }
    return mismatches;
}

std::vector<std::size_t> timed_verify_program_packed(const Program &program, const PackedExamples &packed,
                                                      int num_outputs, ProfileData *profile) {
    const auto start = Clock::now();
    std::vector<std::size_t> mismatches = verify_program_packed(program, packed, num_outputs);
    if (profile != nullptr) {
        profile->packed_verification_seconds += elapsed_seconds(start);
        profile->verification_examples += packed.width;
    }
    return mismatches;
}

// Rows of the whole quantified domain on which `program` is wrong; the verifier keeps the time itself.
std::vector<Example> symbolic_counterexamples(SymbolicVerifier &verifier, const Program &program,
                                              std::size_t max_counterexamples, ProfileData *profile) {
    return verifier.find_counterexamples(program, max_counterexamples, std::nullopt, profile);
}

// Counterexample-guided synthesis. `cfg.examples` is checked natively with packed simulation; when `verifier` is
// set (quantified datasets that are not unrolled) a candidate that passes all of them is additionally proven for
// the whole quantified domain, and any counterexample is appended to `learned` and encoded into the solver.
z3::check_result solve_with_cegis(z3::context &ctx, z3::solver &solver, const Config &cfg, const ProgramSpec &spec,
                                  const SolveOptions &options, SymbolicVerifier *verifier,
                                  std::vector<Example> &learned, std::optional<Program> &program) {
    const PackedExamples packed_examples = pack_examples(cfg.examples, spec.num_inputs, spec.num_outputs);
    boost::dynamic_bitset<> active(cfg.examples.size());
    const std::size_t initial_count = std::min(options.cegis_initial_size, cfg.examples.size());
    active.set(0, initial_count, true);
    log(options.logger, log_level::kProgress, "CEGIS starting with {}/{} examples{}", initial_count,
        cfg.examples.size(), verifier != nullptr ? " (symbolic verification over the full domain)" : "");
    add_example_constraints(ctx, solver, std::span(cfg.examples).first(initial_count), "cegis0", spec,
                            options.encoding, options.profile);

    std::size_t iteration = 0;
    while (true) {
        const z3::check_result result =
            timed_check(solver, options.profile, options.logger, std::format("CEGIS iteration {}", iteration));
        if (result != z3::sat) return result;

        program = timed_extract_program(ctx, solver.get_model(), spec, options.profile);
        const std::vector<std::size_t> mismatches =
            timed_verify_program_packed(*program, packed_examples, spec.num_outputs, options.profile);
        log(options.logger, log_level::kTrace, "CEGIS iteration {} verification found {} mismatches", iteration,
            mismatches.size());

        std::vector<Example> counterexamples;
        if (mismatches.empty()) {
            if (verifier == nullptr) return result;
            counterexamples =
                symbolic_counterexamples(*verifier, *program, options.cegis_counterexamples, options.profile);
            if (counterexamples.empty()) return result;
            learned.insert(learned.end(), counterexamples.begin(), counterexamples.end());
        } else {
            counterexamples.reserve(options.cegis_counterexamples);
            for (const std::size_t idx : mismatches) {
                if (!active.test(idx)) {
                    active.set(idx);
                    counterexamples.push_back(cfg.examples[idx]);
                }
                if (counterexamples.size() >= options.cegis_counterexamples) break;
            }
            if (counterexamples.empty()) {
                throw std::runtime_error("CEGIS candidate failed on already constrained examples");
            }
        }
        ++iteration;
        add_example_constraints(ctx, solver, counterexamples, std::format("cegis{}", iteration), spec,
                                options.encoding, options.profile);
        log(options.logger, log_level::kProgress, "CEGIS added {} counterexamples in iteration {}",
            counterexamples.size(), iteration);
    }
}

// The examples [begin, end) of the dataset: what `--batch-size` hands to the solver in one piece.
struct Batch {
    std::size_t index = 0;
    std::size_t begin = 0;
    std::size_t end = 0;
};

std::vector<Batch> example_batches(const Config &cfg, const SolveOptions &options) {
    const std::size_t total = cfg.examples.size();
    const std::size_t batch_size = std::max<std::size_t>(1, options.batch_size.value_or(total));
    std::vector<Batch> batches;
    for (std::size_t begin = 0; begin < total; begin += batch_size) {
        batches.push_back({.index = batches.size(), .begin = begin, .end = std::min(begin + batch_size, total)});
    }
    return batches;
}

void add_batch(z3::context &ctx, z3::solver &solver, const Config &cfg, const ProgramSpec &spec,
               const SolveOptions &options, const Batch &batch) {
    add_example_constraints(ctx, solver, std::span(cfg.examples).subspan(batch.begin, batch.end - batch.begin),
                            std::format("b{}", batch.index), spec, options.encoding, options.profile);
}

z3::check_result solve_with_batches(z3::context &ctx, z3::solver &solver, const Config &cfg, const ProgramSpec &spec,
                                    const SolveOptions &options) {
    z3::check_result result = z3::unknown;
    for (const Batch &batch : example_batches(cfg, options)) {
        const std::size_t number = batch.index + 1;
        log(options.logger, log_level::kTrace, "Encoding batch {} examples [{}, {})", number, batch.begin, batch.end);
        add_batch(ctx, solver, cfg, spec, options, batch);
        if (options.do_all) continue;
        result = timed_check(solver, options.profile, options.logger, std::format("Batch {}", number));
        if (result != z3::sat) break;
        log(options.logger, log_level::kProgress, "Processed {}/{} examples", batch.end, cfg.examples.size());
    }
    if (options.do_all) {
        result = timed_check(solver, options.profile, options.logger, "All batches");
    }
    return result;
}

SolveStatus map_status(z3::check_result result) {
    if (result == z3::sat) return SolveStatus::Sat;
    if (result == z3::unsat) return SolveStatus::Unsat;
    return SolveStatus::Unknown;
}

void require_materialized(const Config &cfg, const std::string &what) {
    if (cfg.fully_materialized) return;
    throw std::runtime_error(std::format("{} needs the full dataset, but its quantified domain has {} rows and was "
                                         "not unrolled; raise --max-materialized-examples to unroll it",
                                         what, cfg.domain_size));
}

z3::solver create_base_solver(z3::context &ctx, const ProgramSpec &spec, const SolveOptions &options) {
    z3::solver solver = make_solver(ctx, options.solver);
    add_exprs(solver, build_program(ctx, spec, options.encoding, options.profile));
    add_exprs(solver, build_assumption_constraints(ctx, spec, options.assumptions));
    return solver;
}

// The program spelled out by the assumptions, if they leave the solver no choice and the structural constraints
// can be checked without it.
std::optional<Program> directly_checkable_program(const ProgramSpec &spec, const SolveOptions &options) {
    if (options.encoding.force_ordered || options.encoding.force_useful) return std::nullopt;
    return complete_program(options.assumptions, spec);
}

// Decides what the solver would: whether `program` satisfies the encoding's structural constraints and every
// example (for a domain that is not unrolled: every row of the quantified spec).
bool assumed_program_is_correct(const Program &program, const Config &cfg, const ProgramSpec &spec,
                                SymbolicVerifier *verifier, ProfileData *profile) {
    if (validate_program_invariants(program, spec.num_inputs, spec.num_outputs).has_value()) return false;
    // Every function has a lookup table in the order of the encoding (see `normalize_lut`).
    if (!spec.lut3 && !std::ranges::all_of(program.instrs, encodable_operands)) return false;
    if (!timed_verify_program(program, cfg.examples, spec.num_inputs, spec.num_outputs, profile).empty()) return false;
    return verifier == nullptr || symbolic_counterexamples(*verifier, program, 1, profile).empty();
}

z3::solver create_fully_constrained_solver(z3::context &ctx, const Config &cfg, const ProgramSpec &spec,
                                          const SolveOptions &options) {
    z3::solver solver = create_base_solver(ctx, spec, options);
    for (const Batch &batch : example_batches(cfg, options)) add_batch(ctx, solver, cfg, spec, options, batch);
    return solver;
}

}  // namespace

SolveResult solve_config(const Config &cfg, const SolveOptions &options) {
    const ProgramSpec spec = make_program_spec(cfg, options.lut3);
    // Quantified domains that were not unrolled can only be solved by CEGIS against the symbolic verifier.
    std::unique_ptr<SymbolicVerifier> verifier;
    if (!cfg.fully_materialized) {
        if (options.do_all) require_materialized(cfg, "--do-all");
        if (!cfg.quantified) throw std::runtime_error("dataset is not materialized and has no quantified spec");
        verifier = std::make_unique<SymbolicVerifier>(cfg.quantified);
    }
    const auto start = Clock::now();
    std::optional<Program> program;
    std::vector<Example> learned;  // counterexamples discovered symbolically (not part of cfg.examples)
    z3::check_result z3_result = z3::unknown;
    if (std::optional<Program> assumed = directly_checkable_program(spec, options)) {
        // Nothing is left for the solver to choose, and evaluating a program is much cheaper than encoding it.
        log(options.logger, log_level::kProgress,
            "Assumptions fix the whole program; checking it without the solver");
        const bool correct = assumed_program_is_correct(*assumed, cfg, spec, verifier.get(), options.profile);
        z3_result = correct ? z3::sat : z3::unsat;
        program = std::move(assumed);
    } else {
        const bool use_cegis = options.cegis || verifier != nullptr;
        log(options.logger, log_level::kProgress, "Solving with solver={}, mode={}, batch-size={}, {}{}",
            options.solver, use_cegis ? "cegis" : (options.do_all ? "do-all" : "batched"),
            options.batch_size.has_value() ? std::to_string(*options.batch_size) : "all",
            encoding_summary(options.encoding), options.lut3 ? ", gates=lut3" : "");
        z3::context ctx;
        z3::solver solver = create_base_solver(ctx, spec, options);
        z3_result = use_cegis ? solve_with_cegis(ctx, solver, cfg, spec, options, verifier.get(), learned, program)
                              : solve_with_batches(ctx, solver, cfg, spec, options);
        if (z3_result == z3::sat && !program.has_value()) {
            program = timed_extract_program(ctx, solver.get_model(), spec, options.profile);
        }
    }

    SolveResult result;
    result.status = map_status(z3_result);
    result.elapsed_seconds = elapsed_seconds(start);
    if (z3_result != z3::sat) {
        return result;
    }

    program = canonicalize_program(*program, spec.num_inputs);
    // The example basis: the dataset's rows plus anything the symbolic verifier taught us.
    std::vector<Example> merged;
    std::span<const Example> basis = cfg.examples;
    if (!learned.empty()) {
        merged = cfg.examples;
        merged.insert(merged.end(), learned.begin(), learned.end());
        basis = merged;
    }
    if (options.postprocess.enabled) {
        PostProcessOptions postprocess = options.postprocess;
        postprocess.lut3 = options.lut3;
        postprocess.verifier = verifier.get();
        if (verifier != nullptr) {
            // Post-processing filters its rewrites by simulation before proving them, and rows are far cheaper
            // to sample than proofs are to refute, so give it a denser picture of the domain than CEGIS needed.
            if (merged.empty()) merged = cfg.examples;
            const std::vector<Example> samples =
                seed_basis(*cfg.quantified, kPostProcessBasisSize, postprocess.random_seed);
            merged.insert(merged.end(), samples.begin(), samples.end());
            basis = merged;
        }
        program = timed_post_process_program(*program, basis, spec.num_inputs, spec.num_outputs, postprocess,
                                             options.profile);
    }
    if (options.lut3) program = prefer_two_input_gates(*program);
    std::vector<std::size_t> mismatches =
        timed_verify_program(*program, basis, spec.num_inputs, spec.num_outputs, options.profile);
    if (mismatches.empty() && verifier != nullptr) {
        // Final proof over the entire quantified domain.
        if (!symbolic_counterexamples(*verifier, *program, 1, options.profile).empty()) {
            mismatches.push_back(basis.size());
        }
    }
    log(options.logger, log_level::kTrace, "Final verification found {} mismatches", mismatches.size());
    result.program = std::move(program);
    result.mismatch_count = mismatches.size();
    if (!mismatches.empty()) {
        result.status = SolveStatus::VerificationFailed;
    }
    return result;
}

std::string make_smt2(const Config &cfg, const SolveOptions &options) {
    require_materialized(cfg, "--make-smt2");
    const ProgramSpec spec = make_program_spec(cfg, options.lut3);
    z3::context ctx;
    z3::solver solver = create_fully_constrained_solver(ctx, cfg, spec, options);
    return solver.to_smt2();
}

std::string make_dimacs(const Config &cfg, const SolveOptions &options) {
    require_materialized(cfg, "--make-dimacs");
    const ProgramSpec spec = make_program_spec(cfg, options.lut3);
    z3::context ctx;
    z3::solver solver = create_fully_constrained_solver(ctx, cfg, spec, options);

    z3::goal goal(ctx);
    goal.add(solver.assertions());
    const z3::apply_result result = bit_blast_tactic(ctx, "simplify", "tseitin-cnf")(goal);
    if (result.size() != 1) {
        throw std::runtime_error("DIMACS conversion produced multiple subgoals");
    }
    return result[0].dimacs();
}
