#pragma once

#include "assumptions.hpp"
#include "datasets.hpp"
#include "logging.hpp"
#include "postprocess.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <cstddef>
#include <cstdint>

#include <optional>
#include <string>

enum class SolveStatus : std::uint8_t {
    Sat,
    Unsat,
    Unknown,
    VerificationFailed,
};

constexpr std::size_t kDefaultCegisInitialSize = 64;
constexpr std::size_t kDefaultCegisCounterexamples = 1;

struct SolveOptions {
    std::string solver{kDefaultSolver};
    EncodingOptions encoding;
    Assumptions assumptions;
    // Programs consist of three-input lookup tables instead of two-input gates: for the solver, for the
    // assumptions and for post-processing. The result names AND, XOR and OR where a table computes one of them.
    bool lut3 = false;
    std::optional<std::size_t> batch_size;
    bool do_all = false;
    bool cegis = false;
    std::size_t cegis_initial_size = kDefaultCegisInitialSize;
    std::size_t cegis_counterexamples = kDefaultCegisCounterexamples;
    PostProcessOptions postprocess;
    ProfileData *profile = nullptr;
    const Logger *logger = nullptr;
};

struct SolveResult {
    SolveStatus status = SolveStatus::Unknown;
    std::optional<Program> program;
    double elapsed_seconds = 0.0;
    std::size_t mismatch_count = 0;
};

SolveResult solve_config(const Config &cfg, const SolveOptions &options);
std::string make_smt2(const Config &cfg, const SolveOptions &options);
std::string make_dimacs(const Config &cfg, const SolveOptions &options);
