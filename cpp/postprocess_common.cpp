#include "postprocess_internal.hpp"

#include "datasets.hpp"
#include "mask.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <cstddef>

#include <algorithm>
#include <chrono>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

double elapsed_seconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

PostProcessGeneratorRun::PostProcessGeneratorRun(ProfileData *profile, PostProcessGeneratorKind kind,
                                                 double timeout_seconds)
    : profile_(profile), kind_(kind), timeout_seconds_(timeout_seconds), start_(std::chrono::steady_clock::now()) {
    if (profile_ != nullptr) {
        switch (kind_) {
        case PostProcessGeneratorKind::Mask:
            metrics_ = {&profile_->post_processing_mask_generator_seconds,
                        &profile_->post_processing_mask_candidates_considered,
                        &profile_->post_processing_mask_candidates_materialized,
                        &profile_->post_processing_mask_candidates_accepted,
                        &profile_->post_processing_mask_invalid_candidates,
                        &profile_->post_processing_mask_timeout_exits};
            break;
        case PostProcessGeneratorKind::Replacement:
            metrics_ = {&profile_->post_processing_replacement_generator_seconds,
                        &profile_->post_processing_replacement_candidates_considered,
                        &profile_->post_processing_replacement_candidates_materialized,
                        &profile_->post_processing_replacement_candidates_accepted,
                        &profile_->post_processing_replacement_invalid_candidates,
                        &profile_->post_processing_replacement_timeout_exits};
            break;
        case PostProcessGeneratorKind::Resynthesis:
            metrics_ = {&profile_->post_processing_resynthesis_generator_seconds,
                        &profile_->post_processing_resynthesis_candidates_considered,
                        &profile_->post_processing_resynthesis_candidates_materialized,
                        &profile_->post_processing_resynthesis_candidates_accepted,
                        &profile_->post_processing_resynthesis_invalid_candidates,
                        &profile_->post_processing_resynthesis_timeout_exits};
            break;
        }
    }
}

bool PostProcessGeneratorRun::timed_out() {
    if (timeout_seconds_ <= 0.0) return false;
    const bool expired = elapsed_seconds(start_) >= timeout_seconds_;
    if (expired && metrics_.timeout_exits != nullptr && !timeout_recorded_) {
        ++(*metrics_.timeout_exits);
        timeout_recorded_ = true;
    }
    return expired;
}

std::optional<int> PostProcessGeneratorRun::remaining_timeout_ms() {
    if (timeout_seconds_ <= 0.0) return std::nullopt;
    const double remaining = timeout_seconds_ - elapsed_seconds(start_);
    if (remaining <= 0.0) {
        if (metrics_.timeout_exits != nullptr && !timeout_recorded_) {
            ++(*metrics_.timeout_exits);
            timeout_recorded_ = true;
        }
        return 0;
    }
    return std::max(1, static_cast<int>(remaining * 1000.0));
}

void PostProcessGeneratorRun::finish() {
    if (metrics_.seconds == nullptr || finished_) return;
    *metrics_.seconds += elapsed_seconds(start_);
    finished_ = true;
}

void PostProcessGeneratorRun::candidate_considered() {
    if (metrics_.considered != nullptr) {
        ++(*metrics_.considered);
        if (kind_ == PostProcessGeneratorKind::Resynthesis) {
            ++profile_->post_processing_resynthesis_windows_considered;
        }
    }
}

void PostProcessGeneratorRun::candidate_materialized() {
    if (metrics_.materialized != nullptr) ++(*metrics_.materialized);
}

void PostProcessGeneratorRun::candidate_accepted() {
    if (metrics_.accepted != nullptr) ++(*metrics_.accepted);
}

void PostProcessGeneratorRun::invalid_candidate() {
    if (metrics_.invalid != nullptr) ++(*metrics_.invalid);
}

std::string program_key(const Program &program) {
    std::string key;
    for (const auto &instr : program.instrs) {
        key += "T:" + std::to_string(instr.op) + "," + std::to_string(instr.s1) + "," + std::to_string(instr.s2) + ";";
    }
    key += "O:";
    for (const int output : program.outputs) {
        key += std::to_string(output) + ",";
    }
    return key;
}

std::optional<std::string> validate_program_invariants(const Program &program, int num_inputs, int num_outputs) {
    if (num_inputs < 0) return "negative input count";
    if (num_outputs < 0) return "negative output count";
    if (program.outputs.size() != static_cast<std::size_t>(num_outputs)) return "wrong output count";
    for (std::size_t instr_idx = 0; instr_idx < program.instrs.size(); ++instr_idx) {
        const Instruction &instr = program.instrs[instr_idx];
        const int max_source = temp_source(static_cast<int>(instr_idx), num_inputs) - 1;
        if (!known_op(instr.op)) return "unknown operator";
        if (instr.s1 < kSourceConstantOne || instr.s1 > max_source) return "instruction source out of SSA range";
        if (instr.s2 < kSourceConstantOne || instr.s2 > max_source) return "instruction source out of SSA range";
    }
    const int max_output_source = temp_source(static_cast<int>(program.instrs.size()), num_inputs) - 1;
    for (const int output : program.outputs) {
        if (output < kSourceConstantOne || output > max_output_source) return "output source out of range";
    }
    return std::nullopt;
}

void require_valid_program(const Program &program, int num_inputs, int num_outputs, const std::string &context) {
    if (const std::optional<std::string> error = validate_program_invariants(program, num_inputs, num_outputs)) {
        throw std::logic_error(context + ": " + *error);
    }
}

namespace {

void mark_reachable(int source, const Program &program, int num_inputs, std::vector<bool> &reachable) {
    if (!is_temp_source(source, num_inputs, static_cast<int>(program.instrs.size()))) return;
    std::vector<int> to_visit;
    to_visit.push_back(source);
    while (!to_visit.empty()) {
        const int current = to_visit.back();
        to_visit.pop_back();
        if (!is_temp_source(current, num_inputs, static_cast<int>(program.instrs.size()))) continue;

        const auto idx = static_cast<std::size_t>(temp_index_from_source(current, num_inputs));
        if (reachable[idx]) continue;
        reachable[idx] = true;

        const Instruction &instr = program.instrs[idx];
        to_visit.push_back(instr.s2);
        to_visit.push_back(instr.s1);
    }
}

int remap_source(int source, int num_inputs, const std::vector<int> &temp_remap) {
    if (source <= num_inputs) return source;
    const int idx = temp_index_from_source(source, num_inputs);
    if (idx < 0 || static_cast<std::size_t>(idx) >= temp_remap.size()) return source;
    return temp_remap[static_cast<std::size_t>(idx)];
}

std::pair<int, int> ordered_sources_for_op(int op, int s1, int s2) {
    if (is_commutative_op(op) && s2 < s1) return {s2, s1};
    return {s1, s2};
}

using CanonicalInstructionKey = std::tuple<int, int, int>;

CanonicalInstructionKey canonical_instruction_key(const Instruction &instr) {
    return {instr.s2, instr.s1, op_rank(instr.op)};
}

Program canonicalize_program_once(const Program &program, int num_inputs) {
    std::map<int, Instruction> nodes;
    for (std::size_t instr_idx = 0; instr_idx < program.instrs.size(); ++instr_idx) {
        Instruction instr = program.instrs[instr_idx];
        const auto [s1, s2] = ordered_sources_for_op(instr.op, instr.s1, instr.s2);
        instr.s1 = s1;
        instr.s2 = s2;
        nodes.insert_or_assign(temp_source(static_cast<int>(instr_idx), num_inputs), instr);
    }

    std::set<int> reachable;
    std::set<int> visiting;
    auto collect = [&](this auto &self, int source) -> void {
        if (source <= num_inputs) return;
        const auto node = nodes.find(source);
        if (node == nodes.end()) throw std::runtime_error("canonical DAG references missing source");
        if (visiting.contains(source)) throw std::runtime_error("cycle in canonical DAG");
        if (!reachable.insert(source).second) return;
        visiting.insert(source);
        self(node->second.s1);
        self(node->second.s2);
        visiting.erase(source);
    };
    for (const int output : program.outputs) {
        collect(output);
    }

    std::set<int> remaining = std::move(reachable);
    std::map<int, int> remap;
    std::map<CanonicalInstructionKey, int> emitted_by_key;
    Program result;

    auto remapped_source = [&](int source) -> int {
        if (source <= num_inputs) return source;
        const auto it = remap.find(source);
        if (it == remap.end()) throw std::logic_error("canonicalization attempted to remap an unavailable source");
        return it->second;
    };

    while (!remaining.empty()) {
        std::optional<std::tuple<CanonicalInstructionKey, int>> best;
        Instruction best_instr;
        for (const int source : remaining) {
            const Instruction &node = nodes.at(source);
            auto dependency_ready = [&](int operand) {
                if (operand <= num_inputs) return true;
                if (!nodes.contains(operand)) throw std::runtime_error("canonical DAG references missing source");
                return remap.contains(operand);
            };
            if (!dependency_ready(node.s1) || !dependency_ready(node.s2)) continue;

            Instruction remapped{.op = node.op, .s1 = remapped_source(node.s1), .s2 = remapped_source(node.s2)};
            const auto [s1, s2] = ordered_sources_for_op(remapped.op, remapped.s1, remapped.s2);
            remapped.s1 = s1;
            remapped.s2 = s2;
            const CanonicalInstructionKey key = canonical_instruction_key(remapped);
            const auto candidate = std::make_tuple(key, source);
            if (!best.has_value() || candidate < *best) {
                best = candidate;
                best_instr = remapped;
            }
        }
        if (!best.has_value()) throw std::runtime_error("cycle in canonical DAG");

        const auto &[key, old_source] = *best;
        if (const auto emitted = emitted_by_key.find(key); emitted != emitted_by_key.end()) {
            remap[old_source] = emitted->second;
        } else {
            const int new_source = temp_source(static_cast<int>(result.instrs.size()), num_inputs);
            remap[old_source] = new_source;
            emitted_by_key[key] = new_source;
            result.instrs.push_back(best_instr);
        }
        remaining.erase(old_source);
    }

    result.outputs.reserve(program.outputs.size());
    for (const int output : program.outputs) {
        result.outputs.push_back(remapped_source(output));
    }
    return result;
}

}  // namespace

Program materialize_dag(const std::map<int, Instruction> &nodes, std::span<const int> outputs, int num_inputs) {
    Program result;
    std::map<int, int> remap;
    std::set<int> visiting;
    std::set<int> visited;

    auto visit = [&](this auto &self, int source) -> int {
        if (source <= num_inputs) return source;
        if (const auto it = remap.find(source); it != remap.end()) return it->second;
        const auto node = nodes.find(source);
        if (node == nodes.end()) throw std::runtime_error("materialized DAG references missing source");
        if (visiting.contains(source)) throw std::runtime_error("cycle in materialized DAG");
        if (visited.contains(source)) return remap.at(source);

        visiting.insert(source);
        const int s1 = self(node->second.s1);
        const int s2 = self(node->second.s2);
        visiting.erase(source);
        visited.insert(source);

        const int new_source = temp_source(static_cast<int>(result.instrs.size()), num_inputs);
        remap[source] = new_source;
        result.instrs.push_back({node->second.op, s1, s2});
        return new_source;
    };

    result.outputs.reserve(outputs.size());
    for (const int output : outputs) {
        result.outputs.push_back(visit(output));
    }
    return result;
}

Program canonicalize_program(const Program &program, int num_inputs) {
    Program current = program;
    std::set<std::string> seen;
    for (;;) {
        const std::string before = program_key(current);
        if (!seen.insert(before).second) {
            // TODO: decide whether to return the current program or throw an error
            throw std::logic_error("program canonicalization did not converge");
        }
        Program next = canonicalize_program_once(current, num_inputs);
        if (program_key(next) == before) return next;
        current = std::move(next);
    }
}

Program prune_dead_nodes(const Program &program, int num_inputs) {
    std::vector<bool> reachable(program.instrs.size(), false);
    for (const int output : program.outputs) {
        mark_reachable(output, program, num_inputs, reachable);
    }

    std::vector<int> temp_remap(program.instrs.size(), -1);
    Program result;
    result.outputs = program.outputs;
    for (std::size_t idx = 0; idx < program.instrs.size(); ++idx) {
        if (!reachable[idx]) continue;
        temp_remap[idx] = temp_source(static_cast<int>(result.instrs.size()), num_inputs);
        result.instrs.push_back(program.instrs[idx]);
    }
    for (auto &instr : result.instrs) {
        instr.s1 = remap_source(instr.s1, num_inputs, temp_remap);
        instr.s2 = remap_source(instr.s2, num_inputs, temp_remap);
    }
    for (int &output : result.outputs) {
        output = remap_source(output, num_inputs, temp_remap);
    }
    return result;
}

bool push_unique_candidate(std::vector<Program> &candidates, std::set<std::string> &seen, const Program &candidate,
                           const std::string &base_key, VerificationOracle &oracle,
                           PostProcessGeneratorRun &generator) {
    Program canonical;
    try {
        canonical = canonicalize_program(candidate, oracle.num_inputs());
    } catch (const std::exception &) {
        generator.invalid_candidate();
        return false;
    }
    const std::string key = program_key(canonical);
    if (key == base_key || !seen.insert(key).second) return false;
    if (const std::optional<std::string> error =
            validate_program_invariants(canonical, oracle.num_inputs(), oracle.num_outputs())) {
        generator.invalid_candidate();
        return false;
    }
    if (!oracle.verify_candidate(canonical, key, generator.remaining_timeout_ms())) return false;
    candidates.push_back(std::move(canonical));
    generator.candidate_accepted();
    return true;
}
