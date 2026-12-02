#include "datasets.hpp"

#include "quantified_spec.hpp"

#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace {

struct BitList {
    boost::dynamic_bitset<> values;
    boost::dynamic_bitset<> dont_care;

    std::size_t size() const {
        return values.size();
    }

    void push_back(std::optional<bool> value) {
        values.push_back(value.value_or(false));
        dont_care.push_back(!value.has_value());
    }

};

// Dataset expressions are evaluated in 64-bit two's complement with the rules of bit-vector arithmetic, which
// `SymbolicVerifier` lowers the same expressions to (with fewer bits): arithmetic wraps around, and a shift by the
// width or more shifts every bit out.
constexpr std::uint64_t kScalarBits = 64;

constexpr std::uint64_t as_unsigned(std::int64_t value) noexcept {
    return static_cast<std::uint64_t>(value);
}

constexpr std::int64_t as_signed(std::uint64_t value) noexcept {
    return static_cast<std::int64_t>(value);
}

constexpr std::int64_t wrapping_negate(std::int64_t value) noexcept {
    return as_signed(0 - as_unsigned(value));
}

constexpr std::int64_t shift_left(std::int64_t value, std::int64_t count) noexcept {
    return as_unsigned(count) >= kScalarBits ? 0 : as_signed(as_unsigned(value) << count);
}

// An arithmetic shift: the sign bit fills in from the left.
constexpr std::int64_t shift_right(std::int64_t value, std::int64_t count) noexcept {
    if (as_unsigned(count) >= kScalarBits) return value < 0 ? -1 : 0;
    return value >> count;
}

void push_bits(BitList &out, std::int64_t value, std::int64_t width) {
    if (width < 0) {
        throw std::runtime_error("bits() width must be non-negative");
    }
    for (std::int64_t bit = 0; bit < width; ++bit) {
        out.push_back((shift_right(value, bit) & 1) != 0);
    }
}

std::int64_t required_bits(std::int64_t state_count) {
    const auto max_value = static_cast<std::uint64_t>(state_count > 0 ? state_count - 1 : 0);
    return std::max<std::int64_t>(1, std::bit_width(max_value));
}

Example make_example(BitList inputs, BitList outputs, int num_inputs, int num_outputs) {
    if (static_cast<int>(inputs.size()) != num_inputs || static_cast<int>(outputs.size()) != num_outputs) {
        throw std::runtime_error("Example length does not match declared input/output sizes");
    }
    if (inputs.dont_care.any()) {
        throw std::runtime_error("input values cannot be null");
    }

    return {.inputs = std::move(inputs.values),
            .output_values = std::move(outputs.values),
            .output_dont_care = std::move(outputs.dont_care),};
}

std::filesystem::path datasets_directory() {
    if (const char *env_dir = std::getenv("SAT_SYNTH_DATASETS_DIR"); env_dir != nullptr && *env_dir != '\0') {
        std::filesystem::path candidate(env_dir);
        if (std::filesystem::is_directory(candidate)) {
            return candidate;
        }
    }
    const std::vector<std::filesystem::path> candidates = {
        std::filesystem::path(__FILE__).parent_path() / "datasets",
        std::filesystem::current_path() / "cpp" / "datasets",
        std::filesystem::current_path() / "datasets",
    };
    for (const auto &candidate : candidates) {
        if (std::filesystem::is_directory(candidate)) {
            return candidate;
        }
    }
    throw std::runtime_error("Could not locate datasets directory");
}

nlohmann::json load_dataset_spec(const std::string &name) {
    if (name.empty() || name.contains('/') || name.contains('\\') || name.contains("..")) {
        throw std::runtime_error(std::format("unknown dataset: {}", name));
    }
    const std::filesystem::path path = datasets_directory() / std::format("{}.json", name);
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error(std::format("unknown dataset: {}", name));
    }
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error(std::format("unknown dataset: {}", name));
    }
    nlohmann::json spec;
    in >> spec;
    return spec;
}

std::int64_t eval_scalar(const Expr &expr, const EvalEnv &env) {
    struct Visitor {
        const EvalEnv &env;

        static std::int64_t operator()(const Expr::Literal &lit) {
            return lit.value;
        }

        static std::int64_t operator()(const Expr::NullLiteral &) {
            throw std::runtime_error("null cannot be evaluated as a scalar");
        }

        std::int64_t operator()(const Expr::ScalarVar &var) const {
            return env.scalars[var.slot];
        }

        std::int64_t operator()(const Expr::TupleIndex &tuple_idx) const {
            const std::int64_t idx = eval_scalar(*tuple_idx.index, env);
            const auto &tuple = env.tuples[tuple_idx.tuple_slot];
            if (idx < 0 || static_cast<std::size_t>(idx) >= tuple.size()) {
                throw std::runtime_error("Tuple index out of bounds");
            }
            return tuple[static_cast<std::size_t>(idx)];
        }

        std::int64_t operator()(const Expr::Unary &unary) const {
            const std::int64_t val = eval_scalar(*unary.operand, env);
            switch (unary.op) {
                case UnaryOp::LogicalNot:
                    return val == 0 ? 1 : 0;
                case UnaryOp::Negate:
                    return wrapping_negate(val);
                case UnaryOp::BitNot:
                    return ~val;
            }
            return 0;
        }

        std::int64_t operator()(const Expr::Binary &n) const {
            if (n.op == BinaryOp::LogicalAnd) {
                return (eval_scalar(*n.left, env) != 0 && eval_scalar(*n.right, env) != 0) ? 1 : 0;
            }
            if (n.op == BinaryOp::LogicalOr) {
                return (eval_scalar(*n.left, env) != 0 || eval_scalar(*n.right, env) != 0) ? 1 : 0;
            }
            const std::int64_t lhs = eval_scalar(*n.left, env);
            const std::int64_t rhs = eval_scalar(*n.right, env);
            switch (n.op) {
                case BinaryOp::Add:
                    return as_signed(as_unsigned(lhs) + as_unsigned(rhs));
                case BinaryOp::Sub:
                    return as_signed(as_unsigned(lhs) - as_unsigned(rhs));
                case BinaryOp::Mul:
                    return as_signed(as_unsigned(lhs) * as_unsigned(rhs));
                case BinaryOp::Div:
                    if (rhs == 0) throw std::runtime_error("Division by zero in dataset expression");
                    // The smallest integer has no positive counterpart, so its quotient by -1 wraps around.
                    return rhs == -1 ? wrapping_negate(lhs) : lhs / rhs;
                case BinaryOp::Mod:
                    if (rhs == 0) throw std::runtime_error("Modulo by zero in dataset expression");
                    return rhs == -1 ? 0 : lhs % rhs;
                case BinaryOp::Shl:
                    return shift_left(lhs, rhs);
                case BinaryOp::Shr:
                    return shift_right(lhs, rhs);
                case BinaryOp::Lt:
                    return lhs < rhs ? 1 : 0;
                case BinaryOp::Le:
                    return lhs <= rhs ? 1 : 0;
                case BinaryOp::Gt:
                    return lhs > rhs ? 1 : 0;
                case BinaryOp::Ge:
                    return lhs >= rhs ? 1 : 0;
                case BinaryOp::Eq:
                    return lhs == rhs ? 1 : 0;
                case BinaryOp::Ne:
                    return lhs != rhs ? 1 : 0;
                case BinaryOp::BitAnd:
                    return lhs & rhs;
                case BinaryOp::BitXor:
                    return lhs ^ rhs;
                case BinaryOp::BitOr:
                    return lhs | rhs;
                case BinaryOp::LogicalAnd:
                case BinaryOp::LogicalOr:
                    break;
            }
            return 0;
        }

        std::int64_t operator()(const Expr::Ternary &n) const {
            return eval_scalar(*n.cond, env) != 0 ? eval_scalar(*n.then_expr, env) : eval_scalar(*n.else_expr, env);
        }

        std::int64_t operator()(const Expr::RequiredBits &n) const {
            return required_bits(eval_scalar(*n.arg, env));
        }

        std::int64_t operator()(const Expr::Popcount &n) const {
            const auto val = static_cast<std::uint64_t>(eval_scalar(*n.arg, env));
            return static_cast<std::int64_t>(std::popcount(val));
        }

        std::int64_t operator()(const Expr::Count &n) const {
            const auto &tuple = env.tuples[n.tuple_slot];
            const std::int64_t target = eval_scalar(*n.target, env);
            const std::int64_t start = n.start_index ? eval_scalar(*n.start_index, env) : 0;
            std::int64_t matches = 0;
            for (std::size_t idx = static_cast<std::size_t>(std::max<std::int64_t>(0, start)); idx < tuple.size();
                    ++idx) {
                if (tuple[idx] == target) {
                    ++matches;
                }
            }
            return matches;
        }

        std::int64_t operator()(const Expr::Bit &n) const {
            return eval_scalar(*n.arg, env) != 0 ? 1 : 0;
        }

        static std::int64_t operator()(const Expr::Bits &) {
            throw std::runtime_error("Bit-list expression cannot be evaluated as a scalar");
        }

        static std::int64_t operator()(const Expr::StateBits &) {
            throw std::runtime_error("Bit-list expression cannot be evaluated as a scalar");
        }
    } const visitor{env};

    return std::visit(visitor, expr.node);
}

void emit_bits(const Expr &expr, const EvalEnv &env, BitList &out) {
    std::visit(
        [&](const auto &n) {
            using T = std::decay_t<decltype(n)>;
            if constexpr (std::is_same_v<T, Expr::NullLiteral>) {
                out.push_back(std::nullopt);
            } else if constexpr (std::is_same_v<T, Expr::Bit>) {
                out.push_back(eval_scalar(*n.arg, env) != 0);
            } else if constexpr (std::is_same_v<T, Expr::Bits>) {
                push_bits(out, eval_scalar(*n.value, env), eval_scalar(*n.width, env));
            } else if constexpr (std::is_same_v<T, Expr::StateBits>) {
                const std::int64_t width = eval_scalar(*n.width, env);
                for (const std::int64_t state : env.tuples[n.tuple_slot]) {
                    push_bits(out, state, width);
                }
            } else if constexpr (std::is_same_v<T, Expr::Ternary>) {
                if (eval_scalar(*n.cond, env) != 0) {
                    emit_bits(*n.then_expr, env, out);
                } else {
                    emit_bits(*n.else_expr, env, out);
                }
            } else {
                out.push_back(eval_scalar(expr, env) != 0);
            }
        },
        expr.node);
}

// A binary operator of dataset expressions. `longer` is an operator that starts with `text` and must not be
// mistaken for it.
struct BinaryToken {
    int level;
    std::string_view text;
    BinaryOp op;
    std::string_view longer = {};
};

// The binary operators with the precedence of C, from the loosest level to the tightest. Within a level the
// operators are tried in this order, so a token comes before the tokens that it starts with.
constexpr std::array kBinaryTokens = std::to_array<BinaryToken>({
    {.level = 0, .text = "||", .op = BinaryOp::LogicalOr},
    {.level = 1, .text = "&&", .op = BinaryOp::LogicalAnd},
    {.level = 2, .text = "|", .op = BinaryOp::BitOr, .longer = "||"},
    {.level = 3, .text = "^", .op = BinaryOp::BitXor},
    {.level = 4, .text = "&", .op = BinaryOp::BitAnd, .longer = "&&"},
    {.level = 5, .text = "==", .op = BinaryOp::Eq},
    {.level = 5, .text = "!=", .op = BinaryOp::Ne},
    {.level = 6, .text = "<=", .op = BinaryOp::Le},
    {.level = 6, .text = ">=", .op = BinaryOp::Ge},
    {.level = 6, .text = "<", .op = BinaryOp::Lt, .longer = "<<"},
    {.level = 6, .text = ">", .op = BinaryOp::Gt, .longer = ">>"},
    {.level = 7, .text = "<<", .op = BinaryOp::Shl},
    {.level = 7, .text = ">>", .op = BinaryOp::Shr},
    {.level = 8, .text = "+", .op = BinaryOp::Add},
    {.level = 8, .text = "-", .op = BinaryOp::Sub},
    {.level = 9, .text = "*", .op = BinaryOp::Mul},
    {.level = 9, .text = "/", .op = BinaryOp::Div},
    {.level = 9, .text = "%", .op = BinaryOp::Mod},
});
constexpr int kBinaryLevels = kBinaryTokens.back().level + 1;

template <typename VarResolver, typename TupleResolver>
class ExprParser {
public:
    ExprParser(std::string source, VarResolver resolve_var, TupleResolver resolve_tuple)
        : source_(std::move(source)), resolve_var_(std::move(resolve_var)), resolve_tuple_(std::move(resolve_tuple)) {}

    std::unique_ptr<Expr> parse() {
        auto result = parse_ternary();
        skip_ws();
        if (pos_ != source_.size()) {
            throw std::runtime_error(std::format("Unexpected trailing characters in expression: {}", source_));
        }
        return result;
    }

private:
    std::string source_;
    std::size_t pos_ = 0;
    VarResolver resolve_var_;
    TupleResolver resolve_tuple_;

    void skip_ws() {
        while (pos_ < source_.size() && std::isspace(static_cast<unsigned char>(source_[pos_])) != 0) {
            ++pos_;
        }
    }

    bool match(std::string_view token) {
        return match_op(token);
    }

    // Consumes `op` if it comes next, unless what comes next is the operator `longer`.
    bool match_op(std::string_view op, std::string_view longer = {}) {
        skip_ws();
        const std::string_view rem = std::string_view(source_).substr(pos_);
        if (!rem.starts_with(op) || (!longer.empty() && rem.starts_with(longer))) return false;
        pos_ += op.size();
        return true;
    }

    void expect(std::string_view token) {
        if (!match(token)) {
            throw std::runtime_error(std::format("Expected '{}' in expression: {}", token, source_));
        }
    }

    bool at_digit() const {
        return pos_ < source_.size() && std::isdigit(static_cast<unsigned char>(source_[pos_])) != 0;
    }

    std::unique_ptr<Expr> parse_literal() {
        constexpr std::int64_t base = 10;
        std::int64_t val = 0;
        for (; at_digit(); ++pos_) {
            const std::int64_t digit = source_[pos_] - '0';
            if (val > (std::numeric_limits<std::int64_t>::max() - digit) / base) {
                throw std::runtime_error(std::format("Integer literal out of range in expression: {}", source_));
            }
            val = val * base + digit;
        }
        return std::make_unique<Expr>(Expr::Literal{.value = val});
    }

    // The argument and the closing parenthesis of a function of one scalar.
    template <typename Node>
    std::unique_ptr<Expr> parse_call() {
        auto arg = parse_ternary();
        expect(")");
        return std::make_unique<Expr>(Node{.arg = std::move(arg)});
    }

    std::string parse_identifier() {
        skip_ws();
        const std::size_t start = pos_;
        while (pos_ < source_.size() &&
               (std::isalnum(static_cast<unsigned char>(source_[pos_])) != 0 || source_[pos_] == '_')) {
            ++pos_;
        }
        if (pos_ == start) {
            throw std::runtime_error(std::format("Expected identifier in expression: {}", source_));
        }
        return source_.substr(start, pos_ - start);
    }

    std::unique_ptr<Expr> parse_ternary() {
        auto expr = parse_binary(0);
        if (match("?")) {
            auto then_expr = parse_ternary();
            expect(":");
            auto else_expr = parse_ternary();
            return std::make_unique<Expr>(Expr::Ternary{
                .cond = std::move(expr),
                .then_expr = std::move(then_expr),
                .else_expr = std::move(else_expr),
            });
        }
        return expr;
    }

    // The binary operator of `level` that comes next, if any.
    std::optional<BinaryOp> match_binary(int level) {
        for (const BinaryToken &token : kBinaryTokens) {
            if (token.level == level && match_op(token.text, token.longer)) return token.op;
        }
        return std::nullopt;
    }

    // A left-associative chain of the binary operators of `level` over operands of the tighter levels.
    std::unique_ptr<Expr> parse_binary(int level) {
        if (level == kBinaryLevels) return parse_unary();
        auto lhs = parse_binary(level + 1);
        while (const std::optional<BinaryOp> op = match_binary(level)) {
            auto rhs = parse_binary(level + 1);
            lhs = std::make_unique<Expr>(Expr::Binary{.op = *op, .left = std::move(lhs), .right = std::move(rhs)});
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_unary() {
        if (match_op("!", "!=")) {
            return std::make_unique<Expr>(Expr::Unary{.op = UnaryOp::LogicalNot, .operand = parse_unary()});
        }
        if (match("-")) {
            return std::make_unique<Expr>(Expr::Unary{.op = UnaryOp::Negate, .operand = parse_unary()});
        }
        if (match("+")) {
            return parse_unary();
        }
        if (match("~")) {
            return std::make_unique<Expr>(Expr::Unary{.op = UnaryOp::BitNot, .operand = parse_unary()});
        }
        return parse_primary();
    }

    std::unique_ptr<Expr> parse_primary() {
        skip_ws();
        if (match("(")) {
            auto inner = parse_ternary();
            expect(")");
            return inner;
        }
        if (at_digit()) return parse_literal();

        const std::string ident = parse_identifier();
        if (ident == "true") {
            return std::make_unique<Expr>(Expr::Literal{.value = 1});
        }
        if (ident == "false") {
            return std::make_unique<Expr>(Expr::Literal{.value = 0});
        }
        if (ident == "null") {
            return std::make_unique<Expr>(Expr::NullLiteral{});
        }

        if (match("(")) {
            if (ident == "required_bits") return parse_call<Expr::RequiredBits>();
            if (ident == "popcount") return parse_call<Expr::Popcount>();
            if (ident == "bit") return parse_call<Expr::Bit>();
            if (ident == "bits") {
                auto val = parse_ternary();
                expect(",");
                auto width = parse_ternary();
                expect(")");
                return std::make_unique<Expr>(Expr::Bits{.value = std::move(val), .width = std::move(width)});
            }
            if (ident == "state_bits") {
                const std::string tuple_name = parse_identifier();
                expect(",");
                auto width = parse_ternary();
                expect(")");
                return std::make_unique<Expr>(
                    Expr::StateBits{.tuple_slot = resolve_tuple_(tuple_name), .width = std::move(width)});
            }
            if (ident == "count") {
                const std::string tuple_name = parse_identifier();
                expect(",");
                auto target = parse_ternary();
                std::unique_ptr<Expr> start_index;
                if (match(",")) {
                    start_index = parse_ternary();
                }
                expect(")");
                return std::make_unique<Expr>(Expr::Count{
                    .tuple_slot = resolve_tuple_(tuple_name),
                    .target = std::move(target),
                    .start_index = std::move(start_index),
                });
            }
            throw std::runtime_error(std::format("Unknown function '{}' in dataset expression", ident));
        }

        if (match("[")) {
            auto idx = parse_ternary();
            expect("]");
            return std::make_unique<Expr>(
                Expr::TupleIndex{.tuple_slot = resolve_tuple_(ident), .index = std::move(idx)});
        }

        return std::make_unique<Expr>(Expr::ScalarVar{.slot = resolve_var_(ident)});
    }
};

const nlohmann::json *lookup_dotted_path(const nlohmann::json &cfg, std::string_view dotted_path) {
    const nlohmann::json *curr = &cfg;
    std::size_t start = 0;
    while (start <= dotted_path.size()) {
        const std::size_t dot = dotted_path.find('.', start);
        const std::string key(
            dotted_path.substr(start, dot == std::string_view::npos ? std::string_view::npos : dot - start));
        if (!curr->is_object() || !curr->contains(key) || curr->at(key).is_null()) {
            return nullptr;
        }
        curr = &curr->at(key);
        if (dot == std::string_view::npos) {
            return curr;
        }
        start = dot + 1;
    }
    return nullptr;
}

std::int64_t read_param_value(const nlohmann::json &runtime_cfg, const nlohmann::json &param_def) {
    const nlohmann::json &default_val = param_def.at("default");
    const nlohmann::json *found = nullptr;
    if (param_def.contains("path")) {
        const nlohmann::json &path_spec = param_def.at("path");
        if (path_spec.is_string()) {
            found = lookup_dotted_path(runtime_cfg, path_spec.get<std::string>());
        } else if (path_spec.is_array()) {
            for (const auto &candidate : path_spec) {
                found = lookup_dotted_path(runtime_cfg, candidate.get<std::string>());
                if (found != nullptr) {
                    break;
                }
            }
        }
    }
    const nlohmann::json &target = found != nullptr ? *found : default_val;
    if (default_val.is_boolean()) {
        return target.get<bool>() ? 1 : 0;
    }
    return target.get<std::int64_t>();
}

// The number of values in the half-open range [start, end).
std::size_t range_size(std::int64_t start, std::int64_t end) {
    return end <= start ? 0 : static_cast<std::size_t>(as_unsigned(end) - as_unsigned(start));
}

// The last value of [start, end), or `start` if the range is empty.
std::int64_t last_value(std::int64_t start, std::int64_t end) {
    return end <= start ? start : end - 1;
}

// The expressions of the object `spec[key]`, by the name of the variable that each defines.
std::unordered_map<std::string, std::string> read_lets(const nlohmann::json &spec, const char *key) {
    std::unordered_map<std::string, std::string> lets;
    if (!spec.contains(key)) return lets;
    for (const auto &[name, expr_json] : spec.at(key).items()) {
        lets.emplace(name, expr_json.is_string() ? expr_json.get<std::string>() : expr_json.dump());
    }
    return lets;
}

std::size_t saturating_mul(std::size_t lhs, std::size_t rhs) {
    if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
        return std::numeric_limits<std::size_t>::max();
    }
    return lhs * rhs;
}

std::shared_ptr<QuantifiedSpec> compile_dataset_spec(const nlohmann::json &spec, const nlohmann::json &runtime_cfg) {
    auto compiled = std::make_shared<QuantifiedSpec>();
    EvalEnv &env = compiled->env;

    if (spec.contains("params")) {
        for (const auto &[name, param_def] : spec.at("params").items()) {
            const std::size_t slot = env.ensure_scalar_slot(name);
            env.scalars[slot] = read_param_value(runtime_cfg, param_def);
        }
    }

    const std::unordered_map<std::string, std::string> raw_static_lets = read_lets(spec, "let");
    const auto no_tuples = [](const std::string &name) -> std::size_t {
        throw std::runtime_error(std::format("Tuple variable '{}' is not available in static context", name));
    };

    std::set<std::string> compiling_static;
    const auto resolve_static_var = [&](this const auto &self, const std::string &name) -> std::size_t {
        if (auto it = env.scalar_slots.find(name); it != env.scalar_slots.end()) {
            return it->second;
        }
        if (auto it = raw_static_lets.find(name); it != raw_static_lets.end()) {
            if (!compiling_static.insert(name).second) {
                throw std::runtime_error(std::format("Cyclic let definition for variable: {}", name));
            }
            ExprParser parser(it->second, self, no_tuples);
            auto ast = parser.parse();
            const std::int64_t value = eval_scalar(*ast, env);
            const std::size_t slot = env.ensure_scalar_slot(name);
            env.scalars[slot] = value;
            compiling_static.erase(name);
            return slot;
        }
        throw std::runtime_error(std::format("Unknown variable in static dataset expression: {}", name));
    };

    for (const auto &[name, _] : raw_static_lets) {
        (void)resolve_static_var(name);
    }
    compiled->static_slot_count = env.scalars.size();

    auto eval_static_expr = [&](const nlohmann::json &node) -> std::int64_t {
        if (node.is_number_integer()) {
            return node.get<std::int64_t>();
        }
        if (node.is_boolean()) {
            return node.get<bool>() ? 1 : 0;
        }
        if (node.is_string()) {
            ExprParser parser(node.get<std::string>(), resolve_static_var, no_tuples);
            return eval_scalar(*parser.parse(), env);
        }
        throw std::runtime_error("Expected integer, boolean, or expression string in dataset config");
    };

    if (spec.contains("constraints")) {
        for (const auto &constraint : spec.at("constraints")) {
            if (eval_static_expr(constraint.at("check")) == 0) {
                throw std::runtime_error(constraint.at("error").get<std::string>());
            }
        }
    }

    compiled->num_inputs = static_cast<int>(eval_static_expr(spec.at("num_inputs")));
    compiled->num_outputs = static_cast<int>(eval_static_expr(spec.at("num_outputs")));
    const int default_instructions =
        spec.contains("instructions") ? static_cast<int>(eval_static_expr(spec.at("instructions"))) : kDefaultProgramLength;
    compiled->instructions = runtime_cfg.contains("instructions")
                                 ? static_cast<int>(eval_static_expr(runtime_cfg.at("instructions")))
                                 : default_instructions;

    if (spec.contains("forall")) {
        for (const auto &q_json : spec.at("forall")) {
            const std::string var_name = q_json.at("var").get<std::string>();
            if (q_json.contains("range")) {
                const auto &range = q_json.at("range");
                const std::int64_t start = eval_static_expr(range.at(0));
                const std::int64_t end = eval_static_expr(range.at(1));
                const std::size_t slot = env.ensure_scalar_slot(var_name);
                compiled->quantifiers.push_back(Quantifier{Quantifier::Range{.slot = slot, .start = start, .end = end}});
                compiled->domain_size = saturating_mul(compiled->domain_size, range_size(start, end));
            } else if (q_json.contains("values")) {
                std::vector<std::int64_t> values;
                for (const auto &val_json : q_json.at("values")) {
                    values.push_back(eval_static_expr(val_json));
                }
                const std::size_t slot = env.ensure_scalar_slot(var_name);
                compiled->domain_size = saturating_mul(compiled->domain_size, values.size());
                compiled->quantifiers.push_back(Quantifier{Quantifier::Values{.slot = slot, .values = std::move(values)}});
            } else if (q_json.contains("tuple")) {
                const auto &tuple_spec = q_json.at("tuple");
                const std::int64_t signed_size = eval_static_expr(tuple_spec.at("size"));
                if (signed_size < 0) {
                    throw std::runtime_error(std::format("Tuple size must be non-negative for variable: {}", var_name));
                }
                const auto size = static_cast<std::size_t>(signed_size);
                const auto &range = tuple_spec.at("range");
                const std::int64_t start = eval_static_expr(range.at(0));
                const std::int64_t end = eval_static_expr(range.at(1));
                const std::size_t tuple_slot = env.ensure_tuple_slot(var_name);
                env.tuples[tuple_slot].assign(size, start);
                const std::size_t cell_values = range_size(start, end);
                for (std::size_t idx = 0; idx < size; ++idx) {
                    compiled->domain_size = saturating_mul(compiled->domain_size, cell_values);
                }
                compiled->quantifiers.push_back(Quantifier{
                    Quantifier::Tuple{.tuple_slot = tuple_slot, .size = size, .start = start, .end = end}});
            } else {
                throw std::runtime_error(
                    std::format("Unsupported quantifier specification for variable: {}", var_name));
            }
        }
    }

    if (spec.contains("sample_section")) {
        const std::string section = spec.at("sample_section").get<std::string>();
        if (runtime_cfg.contains(section) && runtime_cfg.at(section).is_object() &&
            runtime_cfg.at(section).contains("max_examples")) {
            const std::size_t max_examples = runtime_cfg.at(section).at("max_examples").get<std::size_t>();
            if (max_examples < compiled->domain_size) {
                if (max_examples == 0) {
                    throw std::runtime_error(std::format("{}.max_examples must be positive", section));
                }
                throw std::runtime_error(std::format(
                    "{}.max_examples sampling is not supported by the C++ dataset generator yet", section));
            }
        }
    }

    const std::unordered_map<std::string, std::string> raw_row_lets = read_lets(spec, "let_row");

    std::set<std::string> compiling_row;

    auto resolve_tuple_var = [&](const std::string &name) -> std::size_t {
        if (auto it = env.tuple_slots.find(name); it != env.tuple_slots.end()) {
            return it->second;
        }
        throw std::runtime_error(std::format("Unknown tuple variable in dataset expression: {}", name));
    };

    const auto resolve_row_var = [&](this const auto &self, const std::string &name) -> std::size_t {
        if (auto it = env.scalar_slots.find(name); it != env.scalar_slots.end()) {
            return it->second;
        }
        if (auto it = raw_row_lets.find(name); it != raw_row_lets.end()) {
            if (!compiling_row.insert(name).second) {
                throw std::runtime_error(std::format("Cyclic let_row definition for variable: {}", name));
            }
            ExprParser parser(it->second, self, resolve_tuple_var);
            auto ast = parser.parse();
            const std::size_t slot = env.ensure_scalar_slot(name);
            compiled->row_lets.emplace_back(slot, std::move(ast));
            compiling_row.erase(name);
            return slot;
        }
        throw std::runtime_error(std::format("Unknown variable in dataset expression: {}", name));
    };

    for (const auto &[name, _] : raw_row_lets) {
        (void)resolve_row_var(name);
    }

    auto compile_row_expr = [&](const nlohmann::json &node) -> std::unique_ptr<Expr> {
        const std::string text = node.is_string() ? node.get<std::string>() : node.dump();
        ExprParser parser(text, resolve_row_var, resolve_tuple_var);
        return parser.parse();
    };

    if (spec.contains("where")) {
        compiled->where = compile_row_expr(spec.at("where"));
    }
    for (const auto &in_expr : spec.at("inputs")) {
        compiled->inputs.push_back(compile_row_expr(in_expr));
    }
    for (const auto &out_expr : spec.at("outputs")) {
        compiled->outputs.push_back(compile_row_expr(out_expr));
    }
    return compiled;
}

// Calls `visit` with `scratch` set to every quantifier assignment; the first quantifier varies slowest.
template <typename Visit>
void for_each_point(const QuantifiedSpec &spec, EvalEnv &scratch, const Visit &visit) {
    const auto run = [&spec, &visit, &scratch](this const auto &self, std::size_t q_idx) -> void {
        if (q_idx == spec.quantifiers.size()) {
            visit(scratch);
            return;
        }

        std::visit(
            [&scratch, &self, q_idx](const auto &q) {
                using T = std::decay_t<decltype(q)>;
                if constexpr (std::is_same_v<T, Quantifier::Range>) {
                    for (std::int64_t val = q.start; val < q.end; ++val) {
                        scratch.scalars[q.slot] = val;
                        self(q_idx + 1);
                    }
                } else if constexpr (std::is_same_v<T, Quantifier::Values>) {
                    for (const std::int64_t val : q.values) {
                        scratch.scalars[q.slot] = val;
                        self(q_idx + 1);
                    }
                } else {
                    const auto fill = [&](this auto &fill_self, std::size_t cell) -> void {
                        if (cell == q.size) {
                            self(q_idx + 1);
                            return;
                        }
                        for (std::int64_t val = q.start; val < q.end; ++val) {
                            scratch.tuples[q.tuple_slot][cell] = val;
                            fill_self(cell + 1);
                        }
                    };
                    fill(0);
                }
            },
            spec.quantifiers[q_idx].spec);
    };
    run(0);
}

}  // namespace

std::size_t Example::input_count() const {
    return inputs.size();
}

std::size_t Example::output_count() const {
    return output_values.size();
}

bool Example::input(std::size_t idx) const {
    return inputs[idx];
}

std::optional<bool> Example::output(std::size_t idx) const {
    if (output_dont_care[idx]) {
        return std::nullopt;
    }
    return output_values[idx];
}

void Example::push_input(bool value) {
    inputs.push_back(value);
}

void Example::push_output(std::optional<bool> value) {
    output_values.push_back(value.value_or(false));
    output_dont_care.push_back(!value.has_value());
}

std::vector<std::string> available_dataset_names() {
    std::vector<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(datasets_directory())) {
        if (entry.is_regular_file() && entry.path().extension() == ".json") {
            names.push_back(entry.path().stem().string());
        }
    }
    std::ranges::sort(names);
    return names;
}

nlohmann::json default_dataset_config(const std::string &name) {
    const nlohmann::json spec = load_dataset_spec(name);
    nlohmann::json cfg = spec.value("defaults", nlohmann::json::object());
    cfg["type"] = name;
    cfg["instructions"] = spec.value("instructions", kDefaultProgramLength);
    return cfg;
}

std::int64_t evaluate_scalar(const Expr &expr, const EvalEnv &env) {
    return eval_scalar(expr, env);
}

std::optional<Example> QuantifiedSpec::evaluate_point(EvalEnv &scratch) const {
    for (const auto &[slot, ast] : row_lets) {
        scratch.scalars[slot] = eval_scalar(*ast, scratch);
    }
    if (where && eval_scalar(*where, scratch) == 0) {
        return std::nullopt;
    }
    BitList in_bits;
    for (const auto &ast : inputs) {
        emit_bits(*ast, scratch, in_bits);
    }
    BitList out_bits;
    for (const auto &ast : outputs) {
        emit_bits(*ast, scratch, out_bits);
    }
    return make_example(std::move(in_bits), std::move(out_bits), num_inputs, num_outputs);
}

void QuantifiedSpec::assign_random(EvalEnv &scratch, std::mt19937_64 &rng) const {
    auto pick = [&](std::int64_t start, std::int64_t end) {
        return std::uniform_int_distribution<std::int64_t>(start, last_value(start, end))(rng);
    };
    for (const Quantifier &quantifier : quantifiers) {
        std::visit(
            [&](const auto &q) {
                using T = std::decay_t<decltype(q)>;
                if constexpr (std::is_same_v<T, Quantifier::Range>) {
                    scratch.scalars[q.slot] = pick(q.start, q.end);
                } else if constexpr (std::is_same_v<T, Quantifier::Values>) {
                    if (!q.values.empty()) {
                        scratch.scalars[q.slot] = q.values[pick(0, static_cast<std::int64_t>(q.values.size()))];
                    }
                } else {
                    for (std::size_t cell = 0; cell < q.size; ++cell) {
                        scratch.tuples[q.tuple_slot][cell] = pick(q.start, q.end);
                    }
                }
            },
            quantifier.spec);
    }
}

namespace {

// Moves every quantified variable to the low or high end of its domain.
void assign_corner(const QuantifiedSpec &spec, EvalEnv &env, bool high) {
    for (const Quantifier &quantifier : spec.quantifiers) {
        std::visit(
            [&](const auto &q) {
                using T = std::decay_t<decltype(q)>;
                if constexpr (std::is_same_v<T, Quantifier::Range>) {
                    env.scalars[q.slot] = high ? last_value(q.start, q.end) : q.start;
                } else if constexpr (std::is_same_v<T, Quantifier::Values>) {
                    if (!q.values.empty()) env.scalars[q.slot] = high ? q.values.back() : q.values.front();
                } else {
                    env.tuples[q.tuple_slot].assign(q.size, high ? last_value(q.start, q.end) : q.start);
                }
            },
            quantifier.spec);
    }
}

// Random points may repeat or fall outside the `where` clause, so sampling gets this many attempts per requested
// example, and some more to fill a small basis.
constexpr std::size_t kSeedAttemptsPerExample = 64;
constexpr std::size_t kSeedExtraAttempts = 256;

}  // namespace

std::vector<Example> seed_basis(const QuantifiedSpec &spec, std::size_t count, unsigned seed) {
    std::vector<Example> basis;
    std::set<boost::dynamic_bitset<>> seen;
    EvalEnv env = spec.env;
    count = std::max<std::size_t>(count, 1);

    auto add_current = [&]() {
        if (basis.size() >= count) return;
        std::optional<Example> example = spec.evaluate_point(env);
        if (!example.has_value()) return;
        if (seen.insert(example->inputs).second) basis.push_back(std::move(*example));
    };

    for (const bool high : {false, true}) {
        assign_corner(spec, env, high);
        add_current();
    }
    // Single-variable and single-cell deviations from each corner exercise every quantifier position.
    for (const Quantifier &quantifier : spec.quantifiers) {
        std::visit(
            [&](const auto &q) {
                using T = std::decay_t<decltype(q)>;
                if constexpr (std::is_same_v<T, Quantifier::Range>) {
                    const std::int64_t low = q.start;
                    const std::int64_t high = last_value(q.start, q.end);
                    for (const bool base_high : {false, true}) {
                        assign_corner(spec, env, base_high);
                        env.scalars[q.slot] = base_high ? low : high;
                        add_current();
                    }
                } else if constexpr (std::is_same_v<T, Quantifier::Values>) {
                    if (!q.values.empty()) {
                        for (const bool base_high : {false, true}) {
                            assign_corner(spec, env, base_high);
                            env.scalars[q.slot] = base_high ? q.values.front() : q.values.back();
                            add_current();
                        }
                    }
                } else {
                    const std::int64_t low = q.start;
                    const std::int64_t high = last_value(q.start, q.end);
                    for (const bool base_high : {false, true}) {
                        for (std::size_t cell = 0; cell < q.size; ++cell) {
                            assign_corner(spec, env, base_high);
                            env.tuples[q.tuple_slot][cell] = base_high ? low : high;
                            add_current();
                        }
                    }
                }
            },
            quantifier.spec);
    }

    std::mt19937_64 rng(seed);
    const std::size_t max_attempts = count * kSeedAttemptsPerExample + kSeedExtraAttempts;
    for (std::size_t attempt = 0; attempt < max_attempts && basis.size() < count; ++attempt) {
        spec.assign_random(env, rng);
        add_current();
    }
    return basis;
}

Config build_dataset_from_config(const nlohmann::json &cfg, const DatasetLoadOptions &options) {
    nlohmann::json spec;
    if (cfg.contains("forall")) {
        spec = cfg;
    } else {
        if (!cfg.contains("type")) {
            throw std::runtime_error("dataset config without examples must contain a type");
        }
        const std::string name = cfg.at("type").get<std::string>();
        spec = load_dataset_spec(name);
    }

    const std::shared_ptr<QuantifiedSpec> compiled = compile_dataset_spec(spec, cfg);
    Config dataset {
        .examples = {},
        .num_inputs = compiled->num_inputs,
        .num_outputs = compiled->num_outputs,
        .instructions = compiled->instructions,
        .quantified = compiled,
        .fully_materialized = true,
        .domain_size = compiled->domain_size,
    };

    if (compiled->domain_size <= options.max_materialized_examples) {
        EvalEnv env = compiled->env;
        for_each_point(*compiled, env, [&dataset, compiled](EvalEnv &point) {
            if (auto example = compiled->evaluate_point(point)) {
                dataset.examples.push_back(std::move(*example));
            }
        });
    } else {
        dataset.fully_materialized = false;
        dataset.examples = seed_basis(*compiled, options.basis_size, options.seed);
    }

    if (dataset.examples.empty()) {
        throw std::runtime_error("Dataset contains no examples");
    }
    return dataset;
}

namespace {

// The bits that `text` spells from left to right: character `i` is bit `i`.
boost::dynamic_bitset<> bits_from_text(std::string_view text) {
    boost::dynamic_bitset<> bits(text.size());
    for (std::size_t idx = 0; idx < text.size(); ++idx) {
        if (text[idx] != '0' && text[idx] != '1') {
            throw std::invalid_argument(std::format("Example bits must be 0 or 1: {}", text));
        }
        bits[idx] = text[idx] == '1';
    }
    return bits;
}

}  // namespace

Example make_example(std::string_view inputs, std::string_view outputs, std::optional<std::string_view> dont_care) {
    if (dont_care.has_value() && dont_care->size() != outputs.size()) {
        throw std::invalid_argument("Example needs one don't-care bit per output");
    }
    return {
        .inputs = bits_from_text(inputs),
        .output_values = bits_from_text(outputs),
        .output_dont_care =
            dont_care.has_value() ? bits_from_text(*dont_care) : boost::dynamic_bitset<>(outputs.size()),
    };
}

Example make_example(std::initializer_list<bool> inputs, std::initializer_list<std::optional<bool>> outputs) {
    Example example;
    for (const bool value : inputs) example.push_input(value);
    for (const std::optional<bool> value : outputs) example.push_output(value);
    return example;
}
