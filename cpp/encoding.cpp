#include "encoding.hpp"

#include "assumptions.hpp"
#include "datasets.hpp"
#include "mask.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <cstddef>
#include <cstdint>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// --- Solver variables --------------------------------------------------------------------------------------------
//
// A gate is an operator OP and two source selectors S1 < S2 (S1 == S2 is reserved for XOR, as constant false). A
// lookup table (`ProgramSpec::lut3`) is three source selectors S1 <= S2 <= S3 and an 8-bit table TBL; as in
// `normalize_lut`, only the constant one may occupy several slots, and the table depends on exactly the slots that
// hold another source. An output is a source selector OUT.

// Bits of the operator of a gate: enough for the codes of AND, XOR and OR.
constexpr unsigned kOpBits = 2;
static_assert(std::max({kOpAnd, kOpXor, kOpOr}) < (1 << kOpBits));
constexpr unsigned kLutTableBits = kLutRows;

// Names by operand slot; a gate has the first two slots.
constexpr std::array<const char *, kLutOperands> kSelectorNames{"S1", "S2", "S3"};
constexpr std::array<const char *, kLutOperands> kOperandNames{"LEFT", "RIGHT", "THIRD"};
constexpr const char *kOutputName = "OUT";

struct BvKey {
    std::uint64_t value = 0;
    unsigned bits = 0;

    friend auto operator<=>(const BvKey &left, const BvKey &right) = default;
};

class ExprCache {
public:
    ExprCache(z3::context &ctx, ProfileData *profile) : ctx_(ctx), profile_(profile) {}

    z3::expr bv_val(std::uint64_t value, unsigned bits) {
        const BvKey key{.value = value, .bits = bits};
        const auto it = bv_values_.find(key);
        if (it != bv_values_.end()) {
            if (profile_ != nullptr) ++profile_->bv_cache_hits;
            return it->second;
        }
        if (profile_ != nullptr) ++profile_->bv_cache_misses;
        z3::expr expr = ctx_.bv_val(value, bits);
        bv_values_.emplace(key, expr);
        return expr;
    }

private:
    z3::context &ctx_;
    ProfileData *profile_ = nullptr;
    std::map<BvKey, z3::expr> bv_values_;
};

z3::expr bv_const(z3::context &ctx, const std::string &name, unsigned bits) {
    return ctx.bv_const(name.c_str(), bits);
}

z3::expr op_var(z3::context &ctx, int instr) {
    return bv_const(ctx, bv_name("OP", instr), kOpBits);
}

z3::expr selector_var(z3::context &ctx, const ProgramSpec &spec, int instr, int slot) {
    return bv_const(ctx, bv_name(kSelectorNames[static_cast<std::size_t>(slot)], instr), spec.idx_bits());
}

z3::expr table_var(z3::context &ctx, int instr) {
    return bv_const(ctx, bv_name("TBL", instr), kLutTableBits);
}

z3::expr output_selector_var(z3::context &ctx, const ProgramSpec &spec, int out_idx) {
    return bv_const(ctx, output_selector_name(out_idx), spec.idx_bits());
}

// `--encode-boolean`: the Boolean that stands for "the selector `selector` of instruction or output `idx` picks
// `source`".
z3::expr selector_bool(z3::context &ctx, const char *selector, int idx, std::size_t source) {
    return ctx.bool_const(std::format("{}_{}_eq_{}", selector, idx, source).c_str());
}

// A variable of the test `tag`: the value of an operand, an instruction or an output on all of its examples.
z3::expr test_var(z3::context &ctx, const char *name, const std::string &tag, int idx, unsigned width) {
    return bv_const(ctx, std::format("{}_{}_{}", name, tag, idx), width);
}

z3::expr bv_val(ExprCache &cache, std::uint64_t value, unsigned bits) {
    return cache.bv_val(value, bits);
}

z3::expr bv_val(ExprCache &cache, const PackedMask &mask) {
    if (mask.width() == 0) {
        throw std::runtime_error("cannot encode zero-width packed mask as a bit-vector");
    }
    // The words from the most significant one down; only that one may be narrower than a word.
    const auto words = mask.words();
    const std::size_t high_idx = words.size() - 1;
    const unsigned high_bits = mask.width() - static_cast<unsigned>(high_idx * kMaskWordBits);
    z3::expr result = bv_val(cache, words[high_idx], high_bits);
    for (std::size_t idx = high_idx; idx-- > 0;) {
        result = z3::concat(result, bv_val(cache, words[idx], static_cast<unsigned>(kMaskWordBits)));
    }
    return result;
}

// The value of a source selector that picks `source`.
z3::expr source_index(ExprCache &cache, const ProgramSpec &spec, int source) {
    return bv_val(cache, static_cast<std::uint64_t>(source), spec.idx_bits());
}

z3::expr op_code_expr(ExprCache &cache, int code) {
    return bv_val(cache, static_cast<std::uint64_t>(code), kOpBits);
}

z3::expr apply_operator(int code, const z3::expr &left, const z3::expr &right) {
    if (code == kOpAnd) return left & right;
    if (code == kOpXor) return left ^ right;
    if (code == kOpOr) return left | right;
    throw std::runtime_error("unknown operator code");
}

z3::expr operator_constraint(z3::context &ctx, ExprCache &cache, const z3::expr &op) {
    z3::expr_vector disj(ctx);
    for (const auto &logic_op : logic_operators()) {
        disj.push_back(op == op_code_expr(cache, logic_op.code));
    }
    return z3::mk_or(disj);
}

// `value(logic_op)` for the operator that the variable `op` holds.
template <typename Value>
z3::expr by_operator(ExprCache &cache, const z3::expr &op, const Value &value) {
    const auto &operators = logic_operators();
    z3::expr expr = value(operators.back());
    for (auto it = operators.rbegin() + 1; it != operators.rend(); ++it) {
        expr = z3::ite(op == op_code_expr(cache, it->code), value(*it), expr);
    }
    return expr;
}

z3::expr operator_expr(ExprCache &cache, const z3::expr &op, const z3::expr &left, const z3::expr &right) {
    return by_operator(cache, op,
                       [&](const LogicOperator &logic_op) { return apply_operator(logic_op.code, left, right); });
}

z3::expr operator_rank_expr(ExprCache &cache, const z3::expr &op) {
    return by_operator(cache, op, [&](const LogicOperator &logic_op) {
        return bv_val(cache, static_cast<std::uint64_t>(logic_op.canonical_rank), kOpBits);
    });
}

// The entry of `values` that the selector `idx_var` of `bits` bits picks.
z3::expr select_bv(ExprCache &cache, std::span<const z3::expr> values, const z3::expr &idx_var, unsigned bits,
                   bool balanced) {
    if (values.empty()) {
        throw std::runtime_error("select values must be non-empty");
    }
    const auto picks = [&](std::size_t idx) { return idx_var == bv_val(cache, static_cast<std::uint64_t>(idx), bits); };
    if (!balanced) {
        z3::expr result = values[0];
        for (std::size_t idx = 1; idx < values.size(); ++idx) {
            result = z3::ite(picks(idx), values[idx], result);
        }
        return result;
    }

    const auto build =
        [&](this auto &self, std::size_t lo, std::size_t hi, const z3::expr &default_expr) -> z3::expr {
        if (lo >= hi) return default_expr;
        if (hi - lo == 1) return z3::ite(picks(lo), values[lo], default_expr);
        const std::size_t mid = (lo + hi) / 2;
        const z3::expr right = self(mid, hi, default_expr);
        return self(lo, mid, right);
    };
    return build(1, values.size(), values[0]);
}

// `--force-useful`: an output or a later instruction reads the instruction `instr`.
z3::expr useful_constraint(z3::context &ctx, ExprCache &cache, const ProgramSpec &spec, int instr) {
    const z3::expr self = source_index(cache, spec, temp_source(instr, spec.num_inputs));
    z3::expr_vector useful(ctx);
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        useful.push_back(output_selector_var(ctx, spec, out_idx) == self);
    }
    for (int next = instr + 1; next < spec.program_length; ++next) {
        for (int slot = 0; slot < spec.operand_slots(); ++slot) {
            useful.push_back(selector_var(ctx, spec, next, slot) == self);
        }
    }
    return z3::mk_or(useful);
}

// Every output selects an existing source.
void add_output_selector_constraints(z3::context &ctx, ExprCache &cache, const ProgramSpec &spec,
                                     const EncodingOptions &options, std::vector<z3::expr> &constraints) {
    const z3::expr last_source = source_index(cache, spec, spec.total_sources() - 1);
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        const z3::expr selector = output_selector_var(ctx, spec, out_idx);
        constraints.push_back(z3::ule(selector, last_source));
        if (!options.encode_boolean) continue;
        for (int source = 0; source < spec.total_sources(); ++source) {
            constraints.push_back(selector_bool(ctx, kOutputName, out_idx, static_cast<std::size_t>(source)) ==
                                  (selector == source_index(cache, spec, source)));
        }
    }
}

// Whether `table` ignores the operand in `slot`: its rows with that operand set equal the rows with it clear.
z3::expr lut_ignores_slot(z3::context &ctx, const z3::expr &table, int slot) {
    const int clear_rows = ~lut_operand_table(slot) & kLutTableMask;
    const z3::expr mask = ctx.bv_val(clear_rows, kLutTableBits);
    return (z3::lshr(table, ctx.bv_val(lut_slot_bit(slot), kLutTableBits)) & mask) == (table & mask);
}

// The value of a lookup table on all examples at once: a multiplexer tree over the rows of the table, one level
// per operand.
z3::expr lut_expr(ExprCache &cache, const z3::expr &table, std::span<const z3::expr> operand_values, unsigned width) {
    const z3::expr ones = bv_val(cache, all_ones(width));
    const z3::expr zeros = bv_val(cache, PackedMask(width));
    // The rows whose index agrees with `row` in the slots before `slot`, selected by the operands from `slot` on.
    const auto rows = [&](this auto &self, int slot, int row) -> z3::expr {
        if (slot == kLutOperands) {
            const auto bit = static_cast<unsigned>(row);
            return z3::ite(table.extract(bit, bit) == bv_val(cache, 1, 1), ones, zeros);
        }
        const z3::expr &select = operand_values[static_cast<std::size_t>(slot)];
        const z3::expr if_clear = self(slot + 1, row);
        const z3::expr if_set = self(slot + 1, row | lut_slot_bit(slot));
        return (select & if_set) | (~select & if_clear);
    };
    return rows(0, 0);
}

std::vector<z3::expr> build_lut_program(z3::context &ctx, ExprCache &cache, const ProgramSpec &spec,
                                        const EncodingOptions &options) {
    std::vector<z3::expr> constraints;
    const auto index = [&](int source) { return source_index(cache, spec, source); };
    const z3::expr constant = index(kSourceConstantOne);

    for (int instr = 0; instr < spec.program_length; ++instr) {
        const int self = temp_source(instr, spec.num_inputs);
        const z3::expr table = table_var(ctx, instr);
        std::vector<z3::expr> selectors;
        selectors.reserve(kLutOperands);
        for (int slot = 0; slot < kLutOperands; ++slot) selectors.push_back(selector_var(ctx, spec, instr, slot));

        if (options.force_ordered && instr > 0) {
            // (S3, S2, S1, TBL) ascends strictly, as in the canonical order of post-processing.
            z3::expr ordered = z3::ult(table_var(ctx, instr - 1), table);
            for (int slot = 0; slot < kLutOperands; ++slot) {
                const z3::expr previous = selector_var(ctx, spec, instr - 1, slot);
                const z3::expr &current = selectors[static_cast<std::size_t>(slot)];
                ordered = z3::ult(previous, current) || (previous == current && ordered);
            }
            constraints.push_back(ordered);
        }

        if (options.force_useful) constraints.push_back(useful_constraint(ctx, cache, spec, instr));

        for (int slot = 0; slot < kLutOperands; ++slot) {
            const z3::expr &selector = selectors[static_cast<std::size_t>(slot)];
            if (options.encode_boolean) {
                for (int source = 0; source < self; ++source) {
                    const z3::expr selected = selector_bool(ctx, kSelectorNames[static_cast<std::size_t>(slot)], instr,
                                                            static_cast<std::size_t>(source));
                    constraints.push_back(selected == (selector == index(source)));
                }
            }
            constraints.push_back(z3::ule(selector, index(self - 1)));
            if (slot > 0) {
                const z3::expr &previous = selectors[static_cast<std::size_t>(slot - 1)];
                constraints.push_back(z3::ult(previous, selector) || previous == constant);
            }
            constraints.push_back((selector == constant) == lut_ignores_slot(ctx, table, slot));
        }
    }

    add_output_selector_constraints(ctx, cache, spec, options, constraints);
    return constraints;
}

std::vector<z3::expr> build_gate_program(z3::context &ctx, ExprCache &cache, const ProgramSpec &spec,
                                         const EncodingOptions &options) {
    std::vector<z3::expr> constraints;
    const auto index = [&](int source) { return source_index(cache, spec, source); };
    std::vector<z3::expr> ops;
    std::vector<z3::expr> src1s;
    std::vector<z3::expr> src2s;
    ops.reserve(static_cast<std::size_t>(spec.program_length));
    src1s.reserve(static_cast<std::size_t>(spec.program_length));
    src2s.reserve(static_cast<std::size_t>(spec.program_length));
    for (int instr = 0; instr < spec.program_length; ++instr) {
        ops.push_back(op_var(ctx, instr));
        src1s.push_back(selector_var(ctx, spec, instr, 0));
        src2s.push_back(selector_var(ctx, spec, instr, 1));
    }
    // Z3 numbers expressions in the order of their creation, which shows in the SMT-LIB export and can steer the
    // solver, so the output selectors are declared here, next to the other variables of the program.
    std::vector<z3::expr> output_selectors;
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        output_selectors.push_back(output_selector_var(ctx, spec, out_idx));
    }

    for (int instr = 0; instr < spec.program_length; ++instr) {
        const int self = temp_source(instr, spec.num_inputs);
        const auto at = static_cast<std::size_t>(instr);
        const z3::expr &op = ops[at];
        const z3::expr &src1 = src1s[at];
        const z3::expr &src2 = src2s[at];

        if (options.force_ordered && instr > 0) {
            // (S2, S1, operator rank) ascends strictly, as in the canonical order of post-processing.
            const z3::expr &pre_src1 = src1s[at - 1];
            const z3::expr &pre_src2 = src2s[at - 1];
            const z3::expr pre_rank = operator_rank_expr(cache, ops[at - 1]);
            const z3::expr rank = operator_rank_expr(cache, op);
            constraints.push_back(z3::ule(pre_src2, src2));
            constraints.push_back(z3::implies(pre_src2 == src2, z3::ule(pre_src1, src1)));
            constraints.push_back(z3::implies((pre_src2 == src2) && (pre_src1 == src1), z3::ult(pre_rank, rank)));
        }

        if (options.force_useful) constraints.push_back(useful_constraint(ctx, cache, spec, instr));

        if (options.encode_boolean) {
            for (int source = 0; source < self; ++source) {
                const auto source_idx = static_cast<std::size_t>(source);
                const z3::expr s1_bool = selector_bool(ctx, kSelectorNames[0], instr, source_idx);
                const z3::expr s2_bool = selector_bool(ctx, kSelectorNames[1], instr, source_idx);
                const z3::expr source_bv = index(source);
                constraints.push_back(s1_bool == (src1 == source_bv));
                constraints.push_back(s2_bool == (src2 == source_bv));
            }
        }

        constraints.push_back(operator_constraint(ctx, cache, op));
        constraints.push_back(z3::ule(src1, index(self - 1)));
        constraints.push_back(z3::ule(src2, index(self - 1)));
        constraints.push_back(z3::ult(src1, src2) || ((op == op_code_expr(cache, kOpXor)) && (src1 == src2)));
    }

    add_output_selector_constraints(ctx, cache, spec, options, constraints);
    return constraints;
}

// The value on `packed` of what the selector of operand `slot` of instruction `instr` picks among `values`.
// `--encode-boolean` gives it a variable of its own, which `constrain_operand` ties to the selector Booleans.
z3::expr operand_value(z3::context &ctx, ExprCache &cache, std::span<const z3::expr> values, unsigned width,
                       const std::string &tag, const ProgramSpec &spec, const EncodingOptions &options, int instr,
                       int slot) {
    if (options.encode_boolean) return test_var(ctx, kOperandNames[static_cast<std::size_t>(slot)], tag, instr, width);
    return select_bv(cache, values, selector_var(ctx, spec, instr, slot), spec.idx_bits(), options.balanced_select);
}

// `--encode-boolean`: `operand` equals `values[source]` if the selector `selector` of `idx` picks `source`.
z3::expr constrain_operand(z3::context &ctx, const char *selector, int idx, std::size_t source,
                           const z3::expr &operand, std::span<const z3::expr> values) {
    return z3::implies(selector_bool(ctx, selector, idx, source), operand == values[source]);
}

// The values of the constant, the inputs and every instruction of the program on `packed`, and of its outputs.
PackedTestEncoding build_test(z3::context &ctx, ExprCache &cache, const PackedExamples &packed, const std::string &tag,
                              const ProgramSpec &spec, const EncodingOptions &options) {
    std::vector<z3::expr> constraints;
    std::vector<z3::expr> values;
    values.push_back(bv_val(cache, all_ones(packed.width)));
    for (const auto &input_mask : packed.input_masks) {
        values.push_back(bv_val(cache, input_mask));
    }

    for (int instr = 0; instr < spec.program_length; ++instr) {
        const auto operand = [&](int slot) {
            return operand_value(ctx, cache, values, packed.width, tag, spec, options, instr, slot);
        };
        const auto constrain = [&](int slot, std::size_t source, const z3::expr &value) {
            constraints.push_back(
                constrain_operand(ctx, kSelectorNames[static_cast<std::size_t>(slot)], instr, source, value, values));
        };
        if (spec.lut3) {
            std::vector<z3::expr> operand_values;
            operand_values.reserve(kLutOperands);
            for (int slot = 0; slot < kLutOperands; ++slot) {
                operand_values.push_back(operand(slot));
                if (!options.encode_boolean) continue;
                for (std::size_t source = 0; source < values.size(); ++source) {
                    constrain(slot, source, operand_values.back());
                }
            }
            const z3::expr value = test_var(ctx, "VAL", tag, instr, packed.width);
            constraints.push_back(value == lut_expr(cache, table_var(ctx, instr), operand_values, packed.width));
            values.push_back(value);
            continue;
        }

        const z3::expr op = op_var(ctx, instr);
        const z3::expr value = test_var(ctx, "VAL", tag, instr, packed.width);
        const z3::expr left = operand(0);
        const z3::expr right = operand(1);
        if (options.encode_boolean) {
            for (std::size_t source = 0; source < values.size(); ++source) {
                constrain(0, source, left);
                constrain(1, source, right);
            }
        }
        constraints.push_back(value == operator_expr(cache, op, left, right));
        values.push_back(value);
    }

    std::vector<z3::expr> outputs;
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        if (!options.encode_boolean) {
            outputs.push_back(select_bv(cache, values, output_selector_var(ctx, spec, out_idx), spec.idx_bits(),
                                        options.balanced_select));
            continue;
        }
        const z3::expr output = test_var(ctx, "OUTVAL", tag, out_idx, packed.width);
        for (std::size_t source = 0; source < values.size(); ++source) {
            constraints.push_back(constrain_operand(ctx, kOutputName, out_idx, source, output, values));
        }
        outputs.push_back(output);
    }
    return {.constraints = std::move(constraints), .outputs = std::move(outputs)};
}

int model_value(const z3::model &model, const z3::expr &variable) {
    const z3::expr value = model.eval(variable, true);
    std::uint64_t result = 0;
    if (!Z3_get_numeral_uint64(value.ctx(), value, &result)) {
        throw std::runtime_error(std::format("Model did not provide a concrete value for {}: {}",
                                             variable.to_string(), value.to_string()));
    }
    return static_cast<int>(result);
}

}  // namespace

std::vector<z3::expr> build_program(z3::context &ctx, const ProgramSpec &spec, const EncodingOptions &options,
                                    ProfileData *profile) {
    const auto start = Clock::now();
    ExprCache cache(ctx, profile);
    if (spec.num_inputs <= 0 || spec.num_outputs <= 0 || spec.program_length < 0) {
        throw std::runtime_error("invalid program spec");
    }
    std::vector<z3::expr> constraints =
        spec.lut3 ? build_lut_program(ctx, cache, spec, options) : build_gate_program(ctx, cache, spec, options);
    if (profile != nullptr) {
        profile->structure_encoding_seconds += elapsed_seconds(start);
        profile->structure_constraints += constraints.size();
    }
    return constraints;
}

PackedTestEncoding build_packed_test(z3::context &ctx, std::span<const PackedMask> input_masks, const std::string &tag,
                                     const ProgramSpec &spec, const EncodingOptions &options, ProfileData *profile) {
    if (input_masks.size() != static_cast<std::size_t>(spec.num_inputs)) {
        throw std::runtime_error("packed test input count does not match program spec");
    }
    if (input_masks.empty()) {
        throw std::runtime_error("packed test inputs must be non-empty");
    }
    PackedExamples packed;
    packed.width = input_masks.front().width();
    packed.input_masks.assign(input_masks.begin(), input_masks.end());
    for (const auto &mask : packed.input_masks) {
        if (mask.width() != packed.width) {
            throw std::runtime_error("packed test input mask width mismatch");
        }
    }
    ExprCache cache(ctx, profile);
    return build_test(ctx, cache, packed, tag, spec, options);
}

z3::expr packed_mask_value(z3::context &ctx, const PackedMask &mask) {
    ExprCache cache(ctx, nullptr);
    return bv_val(cache, mask);
}

std::vector<z3::expr> build_assumption_constraints(z3::context &ctx, const ProgramSpec &spec,
                                                   const Assumptions &assumptions) {
    std::vector<z3::expr> constraints;
    const auto index = [&](int source) { return ctx.bv_val(source, spec.idx_bits()); };
    for (const auto &assumed : assumptions.instructions) {
        // An assumption states what the instruction computes; operand order is the encoding's business.
        if (spec.lut3) {
            const Instruction lut = to_lut(assumed.instr);
            const std::array<int, kLutOperands> sources{lut.s1, lut.s2, lut.s3};
            for (int slot = 0; slot < kLutOperands; ++slot) {
                constraints.push_back(selector_var(ctx, spec, assumed.instr_idx, slot) ==
                                      index(sources[static_cast<std::size_t>(slot)]));
            }
            constraints.push_back(table_var(ctx, assumed.instr_idx) == ctx.bv_val(lut.table, kLutTableBits));
            continue;
        }
        const Instruction instr = encoding_operand_order(assumed.instr);
        constraints.push_back(op_var(ctx, assumed.instr_idx) == ctx.bv_val(instr.op, kOpBits));
        constraints.push_back(selector_var(ctx, spec, assumed.instr_idx, 0) == index(instr.s1));
        constraints.push_back(selector_var(ctx, spec, assumed.instr_idx, 1) == index(instr.s2));
    }
    for (const auto &output : assumptions.outputs) {
        constraints.push_back(output_selector_var(ctx, spec, output.out_idx) == index(output.source));
    }
    return constraints;
}

void add_exprs(z3::solver &solver, std::span<const z3::expr> exprs) {
    for (const auto &expr : exprs)
        solver.add(expr);
}

void add_example_constraints(z3::context &ctx, z3::solver &solver, std::span<const Example> examples,
                             const std::string &tag, const ProgramSpec &spec, const EncodingOptions &options,
                             ProfileData *profile) {
    const auto packing_start = Clock::now();
    const PackedExamples packed = pack_examples(examples, spec.num_inputs, spec.num_outputs);
    if (profile != nullptr) {
        profile->example_packing_seconds += elapsed_seconds(packing_start);
        profile->packed_examples += examples.size();
    }

    const auto encoding_start = Clock::now();
    ExprCache cache(ctx, profile);
    const auto [constraints, outputs] = build_test(ctx, cache, packed, tag, spec, options);
    add_exprs(solver, constraints);
    for (std::size_t out_idx = 0; out_idx < outputs.size(); ++out_idx) {
        const z3::expr expected = bv_val(cache, packed.output_values[out_idx]);
        if (!packed.output_dont_care_masks[out_idx].is_zero()) {
            const z3::expr dont_care = bv_val(cache, packed.output_dont_care_masks[out_idx]);
            solver.add((outputs[out_idx] | dont_care) == (expected | dont_care));
        } else {
            solver.add(outputs[out_idx] == expected);
        }
    }
    if (profile != nullptr) {
        profile->example_encoding_seconds += elapsed_seconds(encoding_start);
        profile->example_constraints += constraints.size() + outputs.size();
        ++profile->example_batches;
    }
}

Program extract_program(z3::context &ctx, const z3::model &model, const ProgramSpec &spec) {
    const auto selected = [&](int instr, int slot) { return model_value(model, selector_var(ctx, spec, instr, slot)); };
    Program program;
    program.instrs.reserve(static_cast<std::size_t>(spec.program_length));
    for (int instr = 0; instr < spec.program_length; ++instr) {
        if (spec.lut3) {
            program.instrs.push_back({.op = kOpLut,
                                      .s1 = selected(instr, 0),
                                      .s2 = selected(instr, 1),
                                      .s3 = selected(instr, 2),
                                      .table = model_value(model, table_var(ctx, instr))});
        } else {
            const int op = model_value(model, op_var(ctx, instr));
            program.instrs.push_back(
                {.op = known_op(op) ? op : -1, .s1 = selected(instr, 0), .s2 = selected(instr, 1)});
        }
    }
    program.outputs.reserve(static_cast<std::size_t>(spec.num_outputs));
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        program.outputs.push_back(model_value(model, output_selector_var(ctx, spec, out_idx)));
    }
    return program;
}

z3::tactic bit_blast_tactic(z3::context &ctx, const char *simplifier, const char *backend) {
    return z3::tactic(ctx, simplifier) & z3::tactic(ctx, "propagate-values") & z3::tactic(ctx, "bit-blast") &
           z3::tactic(ctx, backend);
}

z3::solver make_solver(z3::context &ctx, std::string_view solver_choice) {
    if (solver_choice == kSolverZ3) return z3::solver(ctx, "QF_BV");
    if (solver_choice == kSolverSimpleTactic) return bit_blast_tactic(ctx, "simplify", "sat").mk_solver();
    if (solver_choice == kSolverCtxSimplifyTactic) return bit_blast_tactic(ctx, "ctx-simplify", "sat").mk_solver();
    throw std::runtime_error(std::format("Unsupported solver: {}", solver_choice));
}
