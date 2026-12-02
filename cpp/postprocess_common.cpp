#include "postprocess_internal.hpp"

#include "analysis.hpp"
#include "mask.hpp"
#include "postprocess.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <chrono>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

std::uint64_t stable_hash(unsigned seed, std::string_view key, std::size_t salt) {
    // FNV-1a over the key; the seed and the salt are spread over the initial state by the 64-bit golden ratio.
    constexpr std::uint64_t golden_ratio = 0x9e3779b97f4a7c15ULL;
    constexpr std::uint64_t fnv_prime = 1099511628211ULL;
    std::uint64_t hash = static_cast<std::uint64_t>(seed) ^ (salt + golden_ratio);
    for (const char ch : key) {
        hash ^= static_cast<unsigned char>(ch);
        hash *= fnv_prime;
    }
    return hash;
}

namespace {

constexpr double kMillisecondsPerSecond = 1000.0;

}  // namespace

BaseSimulation::BaseSimulation(const Program &base, const PackedExamples &packed)
    : base_(base),
      packed_(packed),
      values_(evaluate_all_sources(base, packed.input_masks, all_ones(packed.width))),
      observability_(values_.size()) {}

const PackedMask &BaseSimulation::observability(int source) {
    std::optional<PackedMask> &cached = observability_[static_cast<std::size_t>(source)];
    if (!cached.has_value()) cached = observability_mask(base_, packed_, values_, source);
    return *cached;
}

GeneratorRun::GeneratorRun(GeneratorContext &context, PostProcessGenerator generator)
    : context_(context),
      stats_(context.profile == nullptr ? nullptr : &context.profile->generator(generator)),
      start_(Clock::now()) {}

GeneratorRun::~GeneratorRun() {
    if (stats_ != nullptr) stats_->seconds += elapsed_seconds(start_);
}

void GeneratorRun::record_timeout() {
    if (stats_ != nullptr && !timeout_recorded_) ++stats_->timeout_exits;
    timeout_recorded_ = true;
}

bool GeneratorRun::done() {
    const std::size_t cap = context_.options.beam_candidates;
    if (cap != 0 && candidates_.size() >= cap) return true;
    const double budget = context_.options.generator_timeout_seconds;
    if (budget <= 0.0 || elapsed_seconds(start_) < budget) return false;
    record_timeout();
    return true;
}

std::optional<int> GeneratorRun::remaining_timeout_ms() {
    const double budget = context_.options.generator_timeout_seconds;
    if (budget <= 0.0) return std::nullopt;
    const double remaining = budget - elapsed_seconds(start_);
    if (remaining <= 0.0) {
        record_timeout();
        return 0;
    }
    return std::max(1, static_cast<int>(remaining * kMillisecondsPerSecond));
}

void GeneratorRun::consider() {
    if (stats_ != nullptr) ++stats_->considered;
}

bool GeneratorRun::submit(const ProgramDag &candidate) {
    if (stats_ != nullptr) ++stats_->materialized;
    Program canonical;
    try {
        canonical = canonicalize_dag(candidate, context_.num_inputs);
    } catch (const std::exception &) {
        if (stats_ != nullptr) ++stats_->invalid;
        return false;
    }
    if (validate_program_invariants(canonical, context_.num_inputs, context_.num_outputs).has_value()) {
        if (stats_ != nullptr) ++stats_->invalid;
        return false;
    }
    std::string key = program_key(canonical);
    if (key == context_.base_key || !context_.seen.insert(std::move(key)).second) return false;
    candidates_.push_back(std::move(canonical));
    if (stats_ != nullptr) ++stats_->accepted;
    return true;
}
