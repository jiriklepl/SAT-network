#include "encoding.hpp"

#include "assumptions.hpp"
#include "datasets.hpp"
#include "mask.hpp"
#include "profile.hpp"
#include "program.hpp"

#include <cstddef>
#include <cstdint>

#include <array>
#include <chrono>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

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

z3::expr bv_val(ExprCache &cache, uint64_t value, unsigned bits) {
    return cache.bv_val(value, bits);
}

z3::expr bv_val(z3::context &ctx, uint64_t value, unsigned bits) {
    return ctx.bv_val(value, bits);
}

z3::expr bv_val(ExprCache &cache, const PackedMask &mask) {
    if (mask.width() == 0) {
        throw std::runtime_error("cannot encode zero-width packed mask as a bit-vector");
    }
    const auto words = mask.words();
    if (mask.width() <= 64) {
        return bv_val(cache, words.empty() ? 0 : words[0], mask.width());
    }

    const std::size_t high_idx = words.size() - 1;
    const unsigned high_bits = mask.width() - static_cast<unsigned>(high_idx * 64);
    z3::expr result = bv_val(cache, words[high_idx], high_bits);
    for (std::size_t idx = high_idx; idx-- > 0;) {
        result = z3::concat(result, bv_val(cache, words[idx], 64));
    }
    return result;
}

z3::expr op_code_expr(ExprCache &cache, int code) {
    return bv_val(cache, static_cast<uint64_t>(code), 2);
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

z3::expr operator_expr(z3::context & /*ctx*/, ExprCache &cache, const z3::expr &op, const z3::expr &left,
                       const z3::expr &right) {
    const auto &operators = logic_operators();
    z3::expr expr = apply_operator(operators.back().code, left, right);
    for (auto it = operators.rbegin() + 1; it != operators.rend(); ++it) {
        expr = z3::ite(op == op_code_expr(cache, it->code), apply_operator(it->code, left, right), expr);
    }
    return expr;
}

z3::expr operator_rank_expr(ExprCache &cache, const z3::expr &op) {
    const auto &operators = logic_operators();
    z3::expr expr = bv_val(cache, static_cast<uint64_t>(operators.back().canonical_rank), 2);
    for (auto it = operators.rbegin() + 1; it != operators.rend(); ++it) {
        expr = z3::ite(op == op_code_expr(cache, it->code), bv_val(cache, static_cast<uint64_t>(it->canonical_rank), 2),
                       expr);
    }
    return expr;
}

z3::expr select_bv(z3::context & /*ctx*/, ExprCache &cache, std::span<const z3::expr> values, const z3::expr &idx_var,
                   unsigned bits, bool balanced) {
    if (values.empty()) {
        throw std::runtime_error("select values must be non-empty");
    }
    if (!balanced) {
        z3::expr result = values[0];
        for (std::size_t idx = 1; idx < values.size(); ++idx) {
            result = z3::ite(idx_var == bv_val(cache, static_cast<uint64_t>(idx), bits), values[idx], result);
        }
        return result;
    }

    const auto build =
        [&](this auto &self, std::size_t lo, std::size_t hi, const z3::expr &default_expr) -> z3::expr {
        if (lo >= hi) return default_expr;
        if (hi - lo == 1) {
            return z3::ite(idx_var == bv_val(cache, static_cast<uint64_t>(lo), bits), values[lo], default_expr);
        }
        const std::size_t mid = (lo + hi) / 2;
        const z3::expr right = self(mid, hi, default_expr);
        return self(lo, mid, right);
    };
    return build(1, values.size(), values[0]);
}

// --- Lookup-table programs (`ProgramSpec::lut3`) ----------------------------------------------------------------
//
// An instruction is three source selectors S1 <= S2 <= S3 and an 8-bit table TBL. As in `normalize_lut`, only the
// constant one may occupy several slots, and the table depends on exactly the slots that hold another source.

constexpr std::array<const char *, kLutOperands> kLutSelectorNames{"S1", "S2", "S3"};
constexpr std::array<const char *, kLutOperands> kLutOperandNames{"LEFT", "RIGHT", "THIRD"};
constexpr unsigned kLutTableBits = kLutRows;

z3::expr lut_selector(z3::context &ctx, const ProgramSpec &spec, int instr, int slot) {
    return bv_const(ctx, bv_name(kLutSelectorNames[static_cast<std::size_t>(slot)], instr), spec.idx_bits());
}

z3::expr lut_table(z3::context &ctx, int instr) {
    return bv_const(ctx, bv_name("TBL", instr), kLutTableBits);
}

std::string selector_bool_name(const char *selector, int instr, std::size_t source) {
    return std::string(selector) + "_" + std::to_string(instr) + "_eq_" + std::to_string(source);
}

// Whether `table` ignores the operand in `slot`: its rows with that operand set equal the rows with it clear.
z3::expr lut_ignores_slot(z3::context &ctx, const z3::expr &table, int slot) {
    int clear_rows = 0;
    for (int row = 0; row < kLutRows; ++row) {
        if ((row & lut_slot_bit(slot)) == 0) clear_rows |= 1 << row;
    }
    const z3::expr mask = ctx.bv_val(clear_rows, kLutTableBits);
    return (z3::lshr(table, ctx.bv_val(lut_slot_bit(slot), kLutTableBits)) & mask) == (table & mask);
}

// The value of a lookup table on all examples at once: a multiplexer tree over the rows of the table.
z3::expr lut_expr(ExprCache &cache, const z3::expr &table, std::span<const z3::expr> operand_values, unsigned width) {
    const z3::expr ones = bv_val(cache, all_ones(width));
    const z3::expr zeros = bv_val(cache, PackedMask(width));
    const auto row = [&](int index) {
        return z3::ite(table.extract(static_cast<unsigned>(index), static_cast<unsigned>(index)) == bv_val(cache, 1, 1),
                       ones, zeros);
    };
    const auto mux = [](const z3::expr &select, const z3::expr &if_set, const z3::expr &if_clear) {
        return (select & if_set) | (~select & if_clear);
    };
    const auto pair = [&](int rows) { return mux(operand_values[2], row(rows + 1), row(rows)); };
    return mux(operand_values[0], mux(operand_values[1], pair(6), pair(4)), mux(operand_values[1], pair(2), pair(0)));
}

std::vector<z3::expr> build_lut_program(z3::context &ctx, ExprCache &cache, const ProgramSpec &spec,
                                        const EncodingOptions &options) {
    std::vector<z3::expr> constraints;
    const auto index = [&](int source) { return bv_val(cache, static_cast<uint64_t>(source), spec.idx_bits()); };
    const z3::expr constant = index(kSourceConstantOne);

    for (int instr = 0; instr < spec.program_length; ++instr) {
        const int self = temp_source(instr, spec.num_inputs);
        const z3::expr table = lut_table(ctx, instr);
        std::vector<z3::expr> selectors;
        for (int slot = 0; slot < kLutOperands; ++slot) selectors.push_back(lut_selector(ctx, spec, instr, slot));

        if (options.force_ordered && instr > 0) {
            // (S3, S2, S1, TBL) ascends strictly, as in the canonical order of post-processing.
            z3::expr ordered = z3::ult(lut_table(ctx, instr - 1), table);
            for (int slot = 0; slot < kLutOperands; ++slot) {
                const z3::expr previous = lut_selector(ctx, spec, instr - 1, slot);
                const z3::expr &current = selectors[static_cast<std::size_t>(slot)];
                ordered = z3::ult(previous, current) || (previous == current && ordered);
            }
            constraints.push_back(ordered);
        }

        if (options.force_useful) {
            z3::expr_vector useful(ctx);
            for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
                useful.push_back(bv_const(ctx, output_selector_name(out_idx), spec.idx_bits()) == index(self));
            }
            for (int next = instr + 1; next < spec.program_length; ++next) {
                for (int slot = 0; slot < kLutOperands; ++slot) {
                    useful.push_back(lut_selector(ctx, spec, next, slot) == index(self));
                }
            }
            constraints.push_back(z3::mk_or(useful));
        }

        for (int slot = 0; slot < kLutOperands; ++slot) {
            const z3::expr &selector = selectors[static_cast<std::size_t>(slot)];
            if (options.encode_boolean) {
                for (int source = 0; source < self; ++source) {
                    const z3::expr selected = ctx.bool_const(
                        selector_bool_name(kLutSelectorNames[static_cast<std::size_t>(slot)], instr,
                                           static_cast<std::size_t>(source))
                            .c_str());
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

    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        const z3::expr selector = bv_const(ctx, output_selector_name(out_idx), spec.idx_bits());
        constraints.push_back(z3::ule(selector, index(spec.total_sources() - 1)));
        if (options.encode_boolean) {
            for (int source = 0; source < spec.total_sources(); ++source) {
                const z3::expr selected = ctx.bool_const(
                    selector_bool_name("OUT", out_idx, static_cast<std::size_t>(source)).c_str());
                constraints.push_back(selected == (selector == index(source)));
            }
        }
    }
    return constraints;
}

// The values of every instruction of a lookup-table program on `packed`; the outputs are selected by the caller.
std::vector<z3::expr> build_lut_values(z3::context &ctx, ExprCache &cache, const PackedExamples &packed,
                                       const std::string &tag, const ProgramSpec &spec, const EncodingOptions &options,
                                       std::vector<z3::expr> &constraints) {
    std::vector<z3::expr> values;
    values.push_back(bv_val(cache, all_ones(packed.width)));
    for (const auto &input_mask : packed.input_masks) values.push_back(bv_val(cache, input_mask));

    for (int instr = 0; instr < spec.program_length; ++instr) {
        const std::string suffix = "_" + tag + "_" + std::to_string(instr);
        std::vector<z3::expr> operand_values;
        for (int slot = 0; slot < kLutOperands; ++slot) {
            const z3::expr selector = lut_selector(ctx, spec, instr, slot);
            if (!options.encode_boolean) {
                operand_values.push_back(
                    select_bv(ctx, cache, values, selector, spec.idx_bits(), options.balanced_select));
                continue;
            }
            const z3::expr operand =
                bv_const(ctx, kLutOperandNames[static_cast<std::size_t>(slot)] + suffix, packed.width);
            for (std::size_t source = 0; source < values.size(); ++source) {
                const z3::expr selected = ctx.bool_const(
                    selector_bool_name(kLutSelectorNames[static_cast<std::size_t>(slot)], instr, source).c_str());
                constraints.push_back(z3::implies(selected, operand == values[source]));
            }
            operand_values.push_back(operand);
        }
        const z3::expr value = bv_const(ctx, "VAL" + suffix, packed.width);
        constraints.push_back(value == lut_expr(cache, lut_table(ctx, instr), operand_values, packed.width));
        values.push_back(value);
    }
    return values;
}

PackedTestEncoding build_test(z3::context &ctx, ExprCache &cache, const PackedExamples &packed, const std::string &tag,
                              const ProgramSpec &spec, const EncodingOptions &options) {
    std::vector<z3::expr> constraints;
    std::vector<z3::expr> values;
    if (spec.lut3) {
        values = build_lut_values(ctx, cache, packed, tag, spec, options, constraints);
    } else {
        values.push_back(bv_val(cache, all_ones(packed.width)));
        for (const auto &input_mask : packed.input_masks) {
            values.push_back(bv_val(cache, input_mask));
        }
    }

    for (int instr = 0; !spec.lut3 && instr < spec.program_length; ++instr) {
        const z3::expr op = bv_const(ctx, bv_name("OP", instr), 2);
        const z3::expr src1 = bv_const(ctx, bv_name("S1", instr), spec.idx_bits());
        const z3::expr src2 = bv_const(ctx, bv_name("S2", instr), spec.idx_bits());
        const z3::expr val = bv_const(ctx, "VAL_" + tag + "_" + std::to_string(instr), packed.width);

        z3::expr left = values[0];
        z3::expr right = values[0];
        if (options.encode_boolean) {
            left = bv_const(ctx, "LEFT_" + tag + "_" + std::to_string(instr), packed.width);
            right = bv_const(ctx, "RIGHT_" + tag + "_" + std::to_string(instr), packed.width);
            for (std::size_t source_idx = 0; source_idx < values.size(); ++source_idx) {
                const z3::expr s1_bool =
                    ctx.bool_const(("S1_" + std::to_string(instr) + "_eq_" + std::to_string(source_idx)).c_str());
                const z3::expr s2_bool =
                    ctx.bool_const(("S2_" + std::to_string(instr) + "_eq_" + std::to_string(source_idx)).c_str());
                constraints.push_back(z3::implies(s1_bool, left == values[source_idx]));
                constraints.push_back(z3::implies(s2_bool, right == values[source_idx]));
            }
        } else {
            left = select_bv(ctx, cache, values, src1, spec.idx_bits(), options.balanced_select);
            right = select_bv(ctx, cache, values, src2, spec.idx_bits(), options.balanced_select);
        }

        constraints.push_back(val == operator_expr(ctx, cache, op, left, right));
        values.push_back(val);
    }

    std::vector<z3::expr> outputs;
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        const z3::expr selector = bv_const(ctx, output_selector_name(out_idx), spec.idx_bits());
        if (options.encode_boolean) {
            const z3::expr out_expr = bv_const(ctx, "OUTVAL_" + tag + "_" + std::to_string(out_idx), packed.width);
            for (std::size_t source_idx = 0; source_idx < values.size(); ++source_idx) {
                const z3::expr selector_bool =
                    ctx.bool_const(("OUT_" + std::to_string(out_idx) + "_eq_" + std::to_string(source_idx)).c_str());
                constraints.push_back(z3::implies(selector_bool, out_expr == values[source_idx]));
            }
            outputs.push_back(out_expr);
        } else {
            outputs.push_back(select_bv(ctx, cache, values, selector, spec.idx_bits(), options.balanced_select));
        }
    }
    return {.constraints = std::move(constraints), .outputs = std::move(outputs)};
}

uint64_t model_bv_uint64(const z3::model &model, const z3::expr &expr, const std::string &name) {
    const z3::expr value = model.eval(expr, true);
    uint64_t result = 0;
    if (!Z3_get_numeral_uint64(value.ctx(), value, &result)) {
        throw std::runtime_error("Model did not provide a concrete value for " + name + ": " + value.to_string());
    }
    return result;
}

}  // namespace

std::vector<z3::expr> build_program(z3::context &ctx, const ProgramSpec &spec, const EncodingOptions &options,
                                    ProfileData *profile) {
    const auto start = Clock::now();
    ExprCache cache(ctx, profile);
    if (spec.num_inputs <= 0 || spec.num_outputs <= 0 || spec.program_length < 0) {
        throw std::runtime_error("invalid program spec");
    }
    if (spec.lut3) {
        std::vector<z3::expr> lut_constraints = build_lut_program(ctx, cache, spec, options);
        if (profile != nullptr) {
            profile->structure_encoding_seconds += elapsed_seconds(start);
            profile->structure_constraints += lut_constraints.size();
        }
        return lut_constraints;
    }
    std::vector<z3::expr> constraints;
    std::vector<z3::expr> ops;
    std::vector<z3::expr> src1s;
    std::vector<z3::expr> src2s;
    std::vector<z3::expr> output_selectors;
    ops.reserve(spec.program_length);
    src1s.reserve(spec.program_length);
    src2s.reserve(spec.program_length);
    for (int instr = 0; instr < spec.program_length; ++instr) {
        ops.push_back(bv_const(ctx, bv_name("OP", instr), 2));
        src1s.push_back(bv_const(ctx, bv_name("S1", instr), spec.idx_bits()));
        src2s.push_back(bv_const(ctx, bv_name("S2", instr), spec.idx_bits()));
    }
    output_selectors.reserve(spec.num_outputs);
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        output_selectors.push_back(bv_const(ctx, output_selector_name(out_idx), spec.idx_bits()));
    }

    for (int instr = 0; instr < spec.program_length; ++instr) {
        const int idx = temp_source(instr, spec.num_inputs);
        const int max_idx = idx - 1;
        const z3::expr &op = ops[instr];
        const z3::expr &src1 = src1s[instr];
        const z3::expr &src2 = src2s[instr];

        if (options.force_ordered && instr > 0) {
            const z3::expr &pre_src1 = src1s[instr - 1];
            const z3::expr &pre_src2 = src2s[instr - 1];
            const z3::expr pre_rank = operator_rank_expr(cache, ops[instr - 1]);
            const z3::expr rank = operator_rank_expr(cache, op);
            constraints.push_back(z3::ule(pre_src2, src2));
            constraints.push_back(z3::implies(pre_src2 == src2, z3::ule(pre_src1, src1)));
            constraints.push_back(z3::implies((pre_src2 == src2) && (pre_src1 == src1), z3::ult(pre_rank, rank)));
        }

        if (options.force_useful) {
            z3::expr_vector useful(ctx);
            const z3::expr idx_bv = bv_val(cache, static_cast<uint64_t>(idx), spec.idx_bits());
            for (const auto &selector : output_selectors)
                useful.push_back(selector == idx_bv);
            for (int next = instr + 1; next < spec.program_length; ++next) {
                useful.push_back(src1s[next] == idx_bv);
                useful.push_back(src2s[next] == idx_bv);
            }
            constraints.push_back(z3::mk_or(useful));
        }

        if (options.encode_boolean) {
            for (int source_idx = 0; source_idx <= max_idx; ++source_idx) {
                const z3::expr s1_bool =
                    ctx.bool_const(("S1_" + std::to_string(instr) + "_eq_" + std::to_string(source_idx)).c_str());
                const z3::expr s2_bool =
                    ctx.bool_const(("S2_" + std::to_string(instr) + "_eq_" + std::to_string(source_idx)).c_str());
                const z3::expr source_bv = bv_val(cache, static_cast<uint64_t>(source_idx), spec.idx_bits());
                constraints.push_back(s1_bool == (src1 == source_bv));
                constraints.push_back(s2_bool == (src2 == source_bv));
            }
        }

        constraints.push_back(operator_constraint(ctx, cache, op));
        constraints.push_back(z3::ule(src1, bv_val(cache, static_cast<uint64_t>(max_idx), spec.idx_bits())));
        constraints.push_back(z3::ule(src2, bv_val(cache, static_cast<uint64_t>(max_idx), spec.idx_bits())));
        constraints.push_back(z3::ult(src1, src2) || ((op == op_code_expr(cache, kOpXor)) && (src1 == src2)));
    }

    const z3::expr max_total_idx = bv_val(cache, static_cast<uint64_t>(spec.total_sources() - 1), spec.idx_bits());
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        const z3::expr &selector = output_selectors[out_idx];
        constraints.push_back(z3::ule(selector, max_total_idx));
        if (options.encode_boolean) {
            for (int source_idx = 0; source_idx < spec.total_sources(); ++source_idx) {
                const z3::expr selector_bool =
                    ctx.bool_const(("OUT_" + std::to_string(out_idx) + "_eq_" + std::to_string(source_idx)).c_str());
                constraints.push_back(selector_bool ==
                                      (selector == bv_val(cache, static_cast<uint64_t>(source_idx), spec.idx_bits())));
            }
        }
    }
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
    for (const auto &assumed : assumptions.instructions) {
        // An assumption states what the instruction computes; operand order is the encoding's business.
        if (spec.lut3) {
            const Instruction lut = to_lut(assumed.instr);
            const std::array<int, kLutOperands> sources{lut.s1, lut.s2, lut.s3};
            for (int slot = 0; slot < kLutOperands; ++slot) {
                constraints.push_back(
                    lut_selector(ctx, spec, assumed.instr_idx, slot) ==
                    bv_val(ctx, static_cast<uint64_t>(sources[static_cast<std::size_t>(slot)]), spec.idx_bits()));
            }
            constraints.push_back(lut_table(ctx, assumed.instr_idx) ==
                                  bv_val(ctx, static_cast<uint64_t>(lut.table), kLutTableBits));
            continue;
        }
        const Instruction instr = encoding_operand_order(assumed.instr);
        constraints.push_back(bv_const(ctx, bv_name("OP", assumed.instr_idx), 2) ==
                              bv_val(ctx, static_cast<uint64_t>(instr.op), 2));
        constraints.push_back(bv_const(ctx, bv_name("S1", assumed.instr_idx), spec.idx_bits()) ==
                              bv_val(ctx, static_cast<uint64_t>(instr.s1), spec.idx_bits()));
        constraints.push_back(bv_const(ctx, bv_name("S2", assumed.instr_idx), spec.idx_bits()) ==
                              bv_val(ctx, static_cast<uint64_t>(instr.s2), spec.idx_bits()));
    }
    for (const auto &output : assumptions.outputs) {
        constraints.push_back(bv_const(ctx, output_selector_name(output.out_idx), spec.idx_bits()) ==
                              bv_val(ctx, static_cast<uint64_t>(output.source), spec.idx_bits()));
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
    PackedExamples packed = pack_examples(examples, spec.num_inputs, spec.num_outputs);
    if (profile != nullptr) {
        profile->example_packing_seconds += elapsed_seconds(packing_start);
        profile->packed_examples += examples.size();
    }

    const auto encoding_start = Clock::now();
    ExprCache cache(ctx, profile);
    auto [constraints, outputs] = build_test(ctx, cache, packed, tag, spec, options);
    add_exprs(solver, constraints);
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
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
        profile->example_constraints += constraints.size() + static_cast<std::size_t>(spec.num_outputs);
        ++profile->example_batches;
    }
}

Program extract_program(z3::context &ctx, const z3::model &model, const ProgramSpec &spec) {
    Program program;
    for (int instr = 0; spec.lut3 && instr < spec.program_length; ++instr) {
        const auto value = [&](const z3::expr &variable) {
            return static_cast<int>(model_bv_uint64(model, variable, variable.to_string()));
        };
        program.instrs.push_back({.op = kOpLut,
                                  .s1 = value(lut_selector(ctx, spec, instr, 0)),
                                  .s2 = value(lut_selector(ctx, spec, instr, 1)),
                                  .s3 = value(lut_selector(ctx, spec, instr, 2)),
                                  .table = value(lut_table(ctx, instr))});
    }
    for (int instr = 0; !spec.lut3 && instr < spec.program_length; ++instr) {
        const int op = static_cast<int>(
            model_bv_uint64(model, bv_const(ctx, bv_name("OP", instr), 2), "OP_" + std::to_string(instr)));
        const int s1 = static_cast<int>(model_bv_uint64(model, bv_const(ctx, bv_name("S1", instr), spec.idx_bits()),
                                                        "S1_" + std::to_string(instr)));
        const int s2 = static_cast<int>(model_bv_uint64(model, bv_const(ctx, bv_name("S2", instr), spec.idx_bits()),
                                                        "S2_" + std::to_string(instr)));
        program.instrs.push_back({known_op(op) ? op : -1, s1, s2});
    }
    for (int out_idx = 0; out_idx < spec.num_outputs; ++out_idx) {
        const std::string name = output_selector_name(out_idx);
        program.outputs.push_back(
            static_cast<int>(model_bv_uint64(model, bv_const(ctx, name, spec.idx_bits()), name)));
    }
    return program;
}

z3::solver make_solver(z3::context &ctx, const std::string &solver_choice) {
    if (solver_choice == "z3") {
        return z3::solver(ctx, "QF_BV");
    }
    if (solver_choice == "simple-tactic") {
        const z3::tactic tactic = z3::tactic(ctx, "simplify") & z3::tactic(ctx, "propagate-values") &
                                  z3::tactic(ctx, "bit-blast") & z3::tactic(ctx, "sat");
        return tactic.mk_solver();
    }
    if (solver_choice == "ctx-simplify-tactic") {
        const z3::tactic tactic = z3::tactic(ctx, "ctx-simplify") & z3::tactic(ctx, "propagate-values") &
                                  z3::tactic(ctx, "bit-blast") & z3::tactic(ctx, "sat");
        return tactic.mk_solver();
    }
    throw std::runtime_error("Unsupported solver: " + solver_choice);
}
