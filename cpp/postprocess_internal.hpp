#pragma once

#include "mask.hpp"
#include "postprocess.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <cstddef>
#include <cstdint>

#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

// --- Canonical form (postprocess_canonical.cpp) ------------------------------------------------------------------

// A program under edit: instructions keyed by source index. Keys need not be dense and an instruction may read a
// source with a larger key, as long as the graph stays acyclic. Unreachable instructions are simply ignored.
struct ProgramDag {
    std::map<int, Instruction> nodes;
    std::vector<int> outputs;
};

ProgramDag to_dag(const Program &program, int num_inputs);
// Smallest source index that is not used by `dag`; a safe key for a new instruction.
int fresh_source(const ProgramDag &dag, int num_inputs);
// Orders, deduplicates and renumbers the reachable instructions. Throws std::runtime_error if `dag` is cyclic or
// reads an instruction that does not exist.
Program canonicalize_dag(const ProgramDag &dag, int num_inputs);

std::string program_key(const Program &program);

// --- Scoring (postprocess_score.cpp) -----------------------------------------------------------------------------

// Lexicographic score of a program within one score phase; smaller is better.
struct ProgramScore {
    std::vector<std::vector<double>> parts;  // one value per metric of the phase; profile metrics have several components
    std::vector<int> outputs;                // deterministic tie-breakers
    std::vector<int> instr_key;
};

bool operator<(const ProgramScore &left, const ProgramScore &right);

ProgramScore score_program(const Program &program, int num_inputs, const PackedExamples &packed,
                           const PostProcessScorePhase &phase, unsigned random_seed);

// --- Candidate generation (postprocess_common.cpp) ---------------------------------------------------------------

// A reproducible hash of `key` that differs between seeds and between salts: what `--seed` turns into the random
// choices of post-processing.
std::uint64_t stable_hash(unsigned seed, std::string_view key, std::size_t salt = 0);

// Values and observability masks of every source of one base program on an example basis.
class BaseSimulation {
public:
    BaseSimulation(const Program &base, const PackedExamples &packed);

    const PackedExamples &packed() const { return packed_; }
    const PackedMask &value(int source) const { return values_[static_cast<std::size_t>(source)]; }
    // Examples on which the value of `source` matters to a cared-for output (see `observability_mask`).
    const PackedMask &observability(int source);

private:
    const Program &base_;
    const PackedExamples &packed_;
    std::vector<PackedMask> values_;
    std::vector<std::optional<PackedMask>> observability_;
};

// Results of local resynthesis keyed by the window function, kept for a whole post-processing run: most windows
// are unchanged from one round to the next. `nullopt` records that no shorter implementation exists.
using ResynthesisCache = std::map<std::string, std::optional<Program>>;

// Everything a generator needs to derive candidates from one canonical base program.
struct GeneratorContext {
    const Program &base;
    const std::string &base_key;
    int num_inputs;
    int num_outputs;
    const PostProcessOptions &options;
    ProfileData *profile;
    BaseSimulation &simulation;
    std::set<std::string> &seen;  // canonical keys of the candidates already derived from `base`
    ResynthesisCache &resynthesis_cache;
};

// One invocation of one generator: enforces the candidate cap and the time budget, collects the candidates in
// canonical form and feeds the per-generator profile counters.
//
// Generators only promise that a candidate is correct on the example basis. The beam search proves the candidates
// it actually wants to keep (see `Search::advance`), so that exact verification is not spent on the rest.
class GeneratorRun {
public:
    GeneratorRun(GeneratorContext &context, PostProcessGenerator generator);
    ~GeneratorRun();

    GeneratorRun(const GeneratorRun &) = delete;
    GeneratorRun &operator=(const GeneratorRun &) = delete;

    // True once the candidate cap is reached or the time budget is spent.
    [[nodiscard]] bool done();
    [[nodiscard]] std::optional<int> remaining_timeout_ms();
    void consider();
    // Canonicalizes `candidate` and collects it unless it equals the base or an earlier candidate.
    bool submit(const ProgramDag &candidate);

    const std::vector<Program> &candidates() const { return candidates_; }
    std::vector<Program> take_candidates() { return std::move(candidates_); }

private:
    GeneratorContext &context_;
    GeneratorProfile *stats_ = nullptr;
    Clock::time_point start_;
    std::vector<Program> candidates_;
    bool timeout_recorded_ = false;

    void record_timeout();
};

// Generators (postprocess_generators.cpp, postprocess_resynthesis.cpp).
void generate_substitution_candidates(GeneratorContext &context, GeneratorRun &run);
void generate_output_select_candidates(GeneratorContext &context, GeneratorRun &run);
void generate_replacement_candidates(GeneratorContext &context, GeneratorRun &run);
void generate_resynthesis_candidates(GeneratorContext &context, GeneratorRun &run);
