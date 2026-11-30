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
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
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

ProgramSpec program_spec(const Config &cfg, const SolveOptions &options) {
    ProgramSpec spec = make_program_spec(cfg);
    spec.lut3 = options.lut3;
    return spec;
}

std::string encoding_summary(const EncodingOptions &encoding) {
    std::ostringstream out;
    out << "encoding{boolean=" << (encoding.encode_boolean ? "on" : "off")
        << ", ordered=" << (encoding.force_ordered ? "on" : "off")
        << ", useful=" << (encoding.force_useful ? "on" : "off")
        << ", balanced-select=" << (encoding.balanced_select ? "on" : "off") << "}";
    return out.str();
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
    if (logger != nullptr) {
        logger->log(3, context + " solver check returned " + check_result_name(result) + " in " +
                           std::to_string(seconds) + " seconds");
    }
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

std::vector<Example> timed_symbolic_check(SymbolicVerifier &verifier, const Program &program,
                                          std::size_t max_counterexamples, ProfileData *profile) {
    return verifier.find_counterexamples(program, max_counterexamples, std::nullopt, profile);
}

// Counterexample-guided synthesis. `cfg.examples` is checked natively with packed simulation; when `verifier` is
// set (quantified datasets that are not unrolled) a candidate that passes all of them is additionally proven for
// the whole quantified domain, and any counterexample is appended to `learned` and encoded into the solver.
z3::check_result solve_with_cegis(z3::context &ctx, z3::solver &solver, const Config &cfg, const ProgramSpec &spec,
                                  const EncodingOptions &encoding, const SolveOptions &options,
                                  SymbolicVerifier *verifier, std::vector<Example> &learned,
                                  std::optional<Program> &program) {
    const PackedExamples packed_examples = pack_examples(cfg.examples, spec.num_inputs, spec.num_outputs);
    boost::dynamic_bitset<> active(cfg.examples.size());
    const std::size_t initial_count = std::min(options.cegis_initial_size, cfg.examples.size());
    active.set(0, initial_count, true);
    if (options.logger != nullptr) {
        options.logger->log(2, "CEGIS starting with " + std::to_string(initial_count) + "/" +
                                   std::to_string(cfg.examples.size()) + " examples" +
                                   (verifier != nullptr ? " (symbolic verification over the full domain)" : ""));
    }
    add_example_constraints(ctx, solver, std::span<const Example>(cfg.examples.begin(), initial_count), "cegis0", spec,
                            encoding, options.profile);

    std::size_t iteration = 0;
    while (true) {
        const z3::check_result result =
            timed_check(solver, options.profile, options.logger, "CEGIS iteration " + std::to_string(iteration));
        if (result != z3::sat) return result;

        program = timed_extract_program(ctx, solver.get_model(), spec, options.profile);
        const std::vector<std::size_t> mismatches =
            timed_verify_program_packed(*program, packed_examples, spec.num_outputs, options.profile);
        if (options.logger != nullptr) {
            options.logger->log(3, "CEGIS iteration " + std::to_string(iteration) + " verification found " +
                                       std::to_string(mismatches.size()) + " mismatches");
        }

        std::vector<Example> counterexamples;
        if (mismatches.empty()) {
            if (verifier == nullptr) return result;
            counterexamples = timed_symbolic_check(*verifier, *program, options.cegis_counterexamples, options.profile);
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
        add_example_constraints(ctx, solver, counterexamples, "cegis" + std::to_string(iteration), spec, encoding,
                                options.profile);
        if (options.logger != nullptr) {
            options.logger->log(2, "CEGIS added " + std::to_string(counterexamples.size()) +
                                       " counterexamples in iteration " + std::to_string(iteration));
        }
    }
}

z3::check_result solve_with_batches(z3::context &ctx, z3::solver &solver, const Config &cfg, const ProgramSpec &spec,
                                    const EncodingOptions &encoding, const SolveOptions &options) {
    z3::check_result result = z3::unknown;
    const std::size_t batch_size = options.batch_size.value_or(cfg.examples.size());
    for (std::size_t offset = 0, batch_idx = 0; offset < cfg.examples.size(); offset += batch_size, ++batch_idx) {
        const std::size_t end = std::min(offset + batch_size, cfg.examples.size());
        if (options.logger != nullptr) {
            options.logger->log(3, "Encoding batch " + std::to_string(batch_idx + 1) + " examples [" +
                                       std::to_string(offset) + ", " + std::to_string(end) + ")");
        }
        add_example_constraints(ctx, solver, std::span<const Example>(cfg.examples.begin() + offset, end - offset),
                                "b" + std::to_string(batch_idx), spec, encoding, options.profile);
        if (!options.do_all) {
            result = timed_check(solver, options.profile, options.logger, "Batch " + std::to_string(batch_idx + 1));
            if (result != z3::sat) break;
            if (options.logger != nullptr) {
                options.logger->log(2, "Processed " + std::to_string(end) + "/" + std::to_string(cfg.examples.size()) +
                                           " examples");
            }
        }
    }
    if (options.do_all) {
        result = timed_check(solver, options.profile, options.logger, "All batches");
    }
    return result;
}

void add_all_example_constraints(z3::context &ctx, z3::solver &solver, const Config &cfg, const ProgramSpec &spec,
                                 const EncodingOptions &encoding, const SolveOptions &options) {
    const std::size_t batch_size = options.batch_size.value_or(cfg.examples.size());
    for (std::size_t offset = 0, batch_idx = 0; offset < cfg.examples.size(); offset += batch_size, ++batch_idx) {
        const std::size_t end = std::min(offset + batch_size, cfg.examples.size());
        add_example_constraints(ctx, solver, std::span<const Example>(cfg.examples.begin() + offset, end - offset),
                                "b" + std::to_string(batch_idx), spec, encoding, options.profile);
    }
}

SolveStatus map_status(z3::check_result result) {
    if (result == z3::sat) return SolveStatus::Sat;
    if (result == z3::unsat) return SolveStatus::Unsat;
    return SolveStatus::Unknown;
}

void require_materialized(const Config &cfg, const std::string &what) {
    if (cfg.fully_materialized) return;
    throw std::runtime_error(what + " needs the full dataset, but its quantified domain has " +
                             std::to_string(cfg.domain_size) +
                             " rows and was not unrolled; raise --max-materialized-examples to unroll it");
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
    return verifier == nullptr || timed_symbolic_check(*verifier, program, 1, profile).empty();
}

z3::solver create_fully_constrained_solver(z3::context &ctx, const Config &cfg, const ProgramSpec &spec,
                                          const SolveOptions &options) {
    z3::solver solver = create_base_solver(ctx, spec, options);
    add_all_example_constraints(ctx, solver, cfg, spec, options.encoding, options);
    return solver;
}

}  // namespace

SolveResult solve_config(const Config &cfg, const SolveOptions &options) {
    const ProgramSpec spec = program_spec(cfg, options);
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
        if (options.logger != nullptr) {
            options.logger->log(2, "Assumptions fix the whole program; checking it without the solver");
        }
        const bool correct = assumed_program_is_correct(*assumed, cfg, spec, verifier.get(), options.profile);
        z3_result = correct ? z3::sat : z3::unsat;
        program = std::move(assumed);
    } else {
        const bool use_cegis = options.cegis || verifier != nullptr;
        if (options.logger != nullptr) {
            const std::string mode = use_cegis ? "cegis" : (options.do_all ? "do-all" : "batched");
            const std::string batch =
                options.batch_size.has_value() ? std::to_string(*options.batch_size) : std::string("all");
            options.logger->log(2, "Solving with solver=" + options.solver + ", mode=" + mode + ", batch-size=" +
                                       batch + ", " + encoding_summary(options.encoding) +
                                       (options.lut3 ? ", gates=lut3" : ""));
        }
        z3::context ctx;
        z3::solver solver = create_base_solver(ctx, spec, options);
        z3_result = use_cegis ? solve_with_cegis(ctx, solver, cfg, spec, options.encoding, options, verifier.get(),
                                                 learned, program)
                              : solve_with_batches(ctx, solver, cfg, spec, options.encoding, options);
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
        const std::vector<Example> remaining =
            verifier->find_counterexamples(*program, 1, std::nullopt, options.profile);
        if (!remaining.empty()) mismatches.push_back(basis.size());
    }
    if (options.logger != nullptr) {
        options.logger->log(3, "Final verification found " + std::to_string(mismatches.size()) + " mismatches");
    }
    result.program = std::move(program);
    result.mismatch_count = mismatches.size();
    if (!mismatches.empty()) {
        result.status = SolveStatus::VerificationFailed;
    }
    return result;
}

std::string make_smt2(const Config &cfg, const SolveOptions &options) {
    require_materialized(cfg, "--make-smt2");
    const ProgramSpec spec = program_spec(cfg, options);
    z3::context ctx;
    z3::solver solver = create_fully_constrained_solver(ctx, cfg, spec, options);
    return solver.to_smt2();
}

std::string make_dimacs(const Config &cfg, const SolveOptions &options) {
    require_materialized(cfg, "--make-dimacs");
    const ProgramSpec spec = program_spec(cfg, options);
    z3::context ctx;
    z3::solver solver = create_fully_constrained_solver(ctx, cfg, spec, options);

    z3::goal goal(ctx);
    goal.add(solver.assertions());
    const z3::tactic tactic = z3::tactic(ctx, "simplify") & z3::tactic(ctx, "propagate-values") &
                              z3::tactic(ctx, "bit-blast") & z3::tactic(ctx, "tseitin-cnf");
    const z3::apply_result result = tactic(goal);
    if (result.size() != 1) {
        throw std::runtime_error("DIMACS conversion produced multiple subgoals");
    }
    return result[0].dimacs();
}
