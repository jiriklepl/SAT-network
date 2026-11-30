#include "postprocess.hpp"

#include "datasets.hpp"
#include "logging.hpp"
#include "postprocess_internal.hpp"
#include "profile.hpp"
#include "program.hpp"
#include "symbolic_verifier.hpp"

#include <cstddef>

#include <algorithm>
#include <array>
#include <iterator>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct GeneratorSpec {
    PostProcessGenerator id;
    void (*generate)(GeneratorContext &context, GeneratorRun &run);
};

// Cheap generators run first; their candidates also shield the SAT-based one from duplicate work.
constexpr std::array<GeneratorSpec, kPostProcessGeneratorCount> kGenerators{{
    {PostProcessGenerator::Substitution, generate_substitution_candidates},
    {PostProcessGenerator::OutputSelect, generate_output_select_candidates},
    {PostProcessGenerator::Replacement, generate_replacement_candidates},
    {PostProcessGenerator::Resynthesis, generate_resynthesis_candidates},
}};

void log(const PostProcessOptions &options, int level, const std::string &message) {
    if (options.logger != nullptr) options.logger->log(level, message);
}

std::string score_phase_summary(const PostProcessScorePhase &phase) {
    std::ostringstream out;
    for (std::size_t idx = 0; idx < phase.size(); ++idx) {
        if (idx != 0) out << ",";
        if (phase[idx].descending) out << "-";
        out << post_process_score_metric_name(phase[idx].metric);
    }
    return out.str();
}

// The state shared by all rounds and phases of one post-processing run.
struct Search {
    VerificationOracle &oracle;
    const PostProcessOptions &options;
    ProfileData *profile;
    ResynthesisCache resynthesis_cache;

    ProgramScore score(const Program &program, const PostProcessScorePhase &phase) const {
        return score_program(program, oracle.num_inputs(), oracle.packed(), phase, options.random_seed);
    }

    // Sorts by score and keeps the best `limit` programs (all of them if `limit` is zero).
    std::vector<Program> best_of(std::vector<Program> programs, const PostProcessScorePhase &phase,
                                 std::size_t limit) const {
        std::vector<std::pair<ProgramScore, Program>> scored;
        scored.reserve(programs.size());
        for (Program &program : programs) {
            ProgramScore program_score = score(program, phase);
            scored.emplace_back(std::move(program_score), std::move(program));
        }
        std::ranges::sort(scored, [](const auto &left, const auto &right) { return left.first < right.first; });
        if (limit != 0 && scored.size() > limit) scored.resize(limit);
        std::vector<Program> result;
        result.reserve(scored.size());
        for (auto &[program_score, program] : scored) result.push_back(std::move(program));
        return result;
    }

    // Single-step rewrites of `state` that are correct on the current example basis, best first.
    std::vector<Program> neighbors(const Program &state, const PostProcessScorePhase &phase) {
        const Program base = canonicalize_program(state, oracle.num_inputs());
        const std::string base_key = program_key(base);
        BaseSimulation simulation(base, oracle.packed());
        std::set<std::string> seen;
        GeneratorContext context{
            .base = base,
            .base_key = base_key,
            .num_inputs = oracle.num_inputs(),
            .num_outputs = oracle.num_outputs(),
            .options = options,
            .profile = profile,
            .simulation = simulation,
            .seen = seen,
            .resynthesis_cache = resynthesis_cache,
        };

        std::vector<Program> candidates;
        for (const GeneratorSpec &generator : kGenerators) {
            GeneratorRun run(context, generator.id);
            generator.generate(context, run);
            log(options, 3,
                "Post-process generator " + std::string(post_process_generator_name(generator.id)) + " proposed " +
                    std::to_string(run.candidates().size()) + " candidates");
            std::vector<Program> proposed = run.take_candidates();
            candidates.insert(candidates.end(), std::make_move_iterator(proposed.begin()),
                              std::make_move_iterator(proposed.end()));
        }
        return best_of(std::move(candidates), phase, options.beam_candidates);
    }

    // The next beam: the best verified, not yet visited neighbors of `beam`. Candidates are proven best first and
    // only until the beam is full, so exact (symbolic) verification is not spent on candidates that would be
    // discarded anyway. Empty when the search space around `beam` is exhausted.
    std::vector<Program> advance(const std::vector<Program> &beam, const PostProcessScorePhase &phase,
                                 std::set<std::string> &visited) {
        for (;;) {
            const std::size_t basis_generation = oracle.basis_generation();
            std::vector<Program> candidates;
            std::set<std::string> proposed;
            for (const Program &state : beam) {
                for (Program &candidate : neighbors(state, phase)) {
                    const std::string key = program_key(candidate);
                    if (!visited.contains(key) && proposed.insert(key).second) candidates.push_back(std::move(candidate));
                }
            }

            std::vector<Program> next;
            for (Program &candidate : best_of(std::move(candidates), phase, 0)) {
                if (next.size() >= options.beam_width) break;
                const std::string key = program_key(candidate);
                visited.insert(key);
                if (oracle.verify_candidate(candidate, key)) {
                    if (profile != nullptr) ++profile->post_processing_candidates_verified;
                    next.push_back(std::move(candidate));
                } else if (profile != nullptr) {
                    ++profile->post_processing_candidates_refuted;
                }
            }
            // Refuted candidates leave counterexamples in the basis; if nothing survived, the generators
            // deserve another look at the same beam with the sharper basis.
            if (!next.empty() || oracle.basis_generation() == basis_generation) return next;
        }
    }

    // Beam search that minimizes the phase's score, starting from `start`.
    //
    // The beam always moves on to its best unvisited neighbors, also when they score no better than the best
    // program found so far. For the default score that is a sideways step (no rewrite makes a program longer)
    // onto programs with other neighbors, which is what leads out of local optima; `plateau_rounds` bounds how
    // many rounds in a row may pass without progress.
    Program run_phase(const Program &start, const PostProcessScorePhase &phase) {
        Program best = start;
        std::vector<Program> beam{start};
        std::set<std::string> visited{program_key(start)};
        std::size_t stale_rounds = 0;

        for (std::size_t round = 1; options.beam_rounds == 0 || round <= options.beam_rounds; ++round) {
            log(options, 3,
                "Post-process round " + std::to_string(round) + " starting with beam size " +
                    std::to_string(beam.size()));
            beam = advance(beam, phase, visited);
            if (beam.empty()) break;

            // Scores are computed afresh: simulation-based metrics move when the basis grows. Only the metrics
            // count as progress; the tie-breakers merely pick a deterministic representative among equals.
            const ProgramScore candidate_score = score(beam.front(), phase);
            const ProgramScore best_score = score(best, phase);
            const bool improved = candidate_score.parts < best_score.parts;
            if (candidate_score < best_score) best = beam.front();
            if (improved) {
                stale_rounds = 0;
                log(options, 2,
                    "Post-process round " + std::to_string(round) + " improved to " +
                        std::to_string(best.instrs.size()) + " instructions");
            } else if (++stale_rounds == options.plateau_rounds) {
                break;
            }
        }
        return score(best, phase) < score(start, phase) ? best : start;
    }
};

}  // namespace

Program post_process_program(const Program &program, std::span<const Example> examples, int num_inputs, int num_outputs,
                             const PostProcessOptions &options, ProfileData *profile) {
    if (!options.enabled || examples.empty()) return program;
    require_valid_program(program, num_inputs, num_outputs, "post-process input program");
    log(options, 2,
        "Post-processing program with " + std::to_string(program.instrs.size()) + " input instructions");

    VerificationOracle oracle(examples, num_inputs, num_outputs, options.verifier, profile);
    Program best = canonicalize_program(options.lut3 ? to_lut_program(program) : program, num_inputs);
    require_valid_program(best, num_inputs, num_outputs, "post-process canonical input program");
    if (!oracle.verify_candidate(best, program_key(best))) return program;

    Search search{.oracle = oracle, .options = options, .profile = profile, .resynthesis_cache = {}};
    for (std::size_t phase_idx = 0; phase_idx < options.score_phases.size(); ++phase_idx) {
        const PostProcessScorePhase &phase = options.score_phases[phase_idx];
        if (phase.empty()) throw std::logic_error("post-process score phase must not be empty");
        log(options, 3,
            "Post-process phase " + std::to_string(phase_idx + 1) + "/" +
                std::to_string(options.score_phases.size()) + " metrics=" + score_phase_summary(phase));
        const std::size_t before = best.instrs.size();
        best = search.run_phase(best, phase);
        if (best.instrs.size() < before) {
            log(options, 2,
                "Post-process phase " + std::to_string(phase_idx + 1) + " reduced program from " +
                    std::to_string(before) + " to " + std::to_string(best.instrs.size()) + " instructions");
        }
    }

    log(options, 2, "Post-processing finished with " + std::to_string(best.instrs.size()) + " output instructions");
    return best;
}
