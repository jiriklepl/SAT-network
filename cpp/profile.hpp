#pragma once

#include <cstddef>
#include <cstdint>

#include <array>
#include <chrono>
#include <string_view>

using Clock = std::chrono::steady_clock;

inline double elapsed_seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Adds the time from its construction to the end of its scope to `*seconds`, if there is such a counter.
class [[nodiscard, maybe_unused]] ScopedTimer {
public:
    explicit ScopedTimer(double *seconds) : seconds_(seconds) {}
    ~ScopedTimer() {
        if (seconds_ != nullptr) *seconds_ += elapsed_seconds(start_);
    }

    ScopedTimer(const ScopedTimer &) = delete;
    ScopedTimer(ScopedTimer &&) = delete;

    ScopedTimer &operator=(const ScopedTimer &) = delete;
    ScopedTimer &operator=(ScopedTimer &&) = delete;

private:
    double *seconds_;
    Clock::time_point start_ = Clock::now();
};

// Post-process candidate generators, in the order in which they run.
enum class PostProcessGenerator : std::uint8_t {
    Substitution,
    OutputSelect,
    Replacement,
    Resynthesis,
};

inline constexpr std::size_t kPostProcessGeneratorCount = 4;

constexpr std::string_view post_process_generator_name(PostProcessGenerator generator) {
    constexpr std::array<std::string_view, kPostProcessGeneratorCount> names{
        "substitution",
        "output_select",
        "replacement",
        "resynthesis",
    };
    return names[static_cast<std::size_t>(generator)];
}

struct GeneratorProfile {
    double seconds = 0.0;
    std::size_t considered = 0;    // rewrites examined (source pairs, instructions, windows)
    std::size_t materialized = 0;  // candidate programs built
    std::size_t accepted = 0;      // distinct candidates handed to the beam search
    std::size_t invalid = 0;       // candidates that violated the program invariants
    std::size_t timeout_exits = 0;
};

struct ProfileData {
    double dataset_generation_seconds = 0.0;
    double structure_encoding_seconds = 0.0;
    double example_packing_seconds = 0.0;
    double example_encoding_seconds = 0.0;
    double z3_solve_seconds = 0.0;
    double model_extraction_seconds = 0.0;
    double post_processing_seconds = 0.0;
    double packed_verification_seconds = 0.0;
    double symbolic_verifier_seconds = 0.0;

    std::size_t structure_constraints = 0;
    std::size_t example_constraints = 0;
    std::size_t example_batches = 0;
    std::size_t packed_examples = 0;
    std::size_t solver_checks = 0;
    std::size_t model_extractions = 0;
    std::size_t post_processing_runs = 0;
    std::size_t post_processing_input_instructions = 0;
    std::size_t post_processing_output_instructions = 0;
    std::size_t post_processing_candidates_verified = 0;  // candidates that the beam search proved correct
    std::size_t post_processing_candidates_refuted = 0;   // candidates that failed verification
    std::array<GeneratorProfile, kPostProcessGeneratorCount> post_processing_generators{};
    std::size_t post_processing_resynthesis_windows_pruned = 0;  // refuted by the gate-count lower bound
    std::size_t post_processing_resynthesis_windows_cached = 0;  // answered from the window-function cache
    std::size_t post_processing_resynthesis_windows_sat = 0;
    std::size_t verification_examples = 0;
    std::size_t symbolic_verifier_checks = 0;
    std::size_t symbolic_counterexamples = 0;
    std::size_t bv_cache_hits = 0;
    std::size_t bv_cache_misses = 0;

    GeneratorProfile &generator(PostProcessGenerator generator) {
        return post_processing_generators[static_cast<std::size_t>(generator)];
    }
    const GeneratorProfile &generator(PostProcessGenerator generator) const {
        return post_processing_generators[static_cast<std::size_t>(generator)];
    }
};
