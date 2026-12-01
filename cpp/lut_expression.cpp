#include "lut_expression.hpp"

#include "program.hpp"

#include <cstddef>

#include <array>
#include <exception>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace {

constexpr std::string_view kOperandNames = "abc";
constexpr std::string_view kBinaryOperators = "&^|";

// The table that copies the operand in `slot`.
constexpr int operand_table(int slot) noexcept {
    int table = 0;
    for (int row = 0; row < kLutRows; ++row) {
        if ((row & lut_slot_bit(slot)) != 0) table |= 1 << row;
    }
    return table;
}
static_assert(operand_table(0) == 0xF0 && operand_table(1) == 0xCC && operand_table(2) == 0xAA);

constexpr int apply_binary(char op, int first, int second) noexcept {
    return op == '&' ? first & second : op == '^' ? first ^ second : first | second;
}

constexpr bool is_word_character(char character) noexcept {
    return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'z') ||
           (character >= 'A' && character <= 'Z') || character == '_';
}

// Recursive descent over
//   or  := xor ('|' xor)*      xor := and ('^' and)*      and := unary ('&' unary)*
//   unary := '~' unary | '(' or ')' | 'a' | 'b' | 'c' | number
class TableParser {
public:
    explicit TableParser(std::string_view text) : text_(text) {}

    int parse() {
        const int table = binary(kBinaryOperators.size() - 1, 0);
        if (!at_end()) fail();
        return table & kLutTableMask;
    }

private:
    // Deep enough for every expression that a person writes, and keeps hostile input off the call stack.
    static constexpr int kMaxDepth = 64;

    [[noreturn]] void fail() const {
        throw std::runtime_error(
            "Invalid lookup table (expected 0x00 to 0xff, or an expression of a, b, c with ~ & ^ |): " +
            std::string(text_));
    }

    void skip_spaces() {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t')) ++pos_;
    }

    bool at_end() {
        skip_spaces();
        return pos_ == text_.size();
    }

    bool accept(char character) {
        if (at_end() || text_[pos_] != character) return false;
        ++pos_;
        return true;
    }

    // The operators of `kBinaryOperators` bind more loosely from left to right.
    int binary(std::size_t level, int depth) {
        const auto operand = [&] { return level == 0 ? unary(depth) : binary(level - 1, depth); };
        int table = operand();
        while (accept(kBinaryOperators[level])) table = apply_binary(kBinaryOperators[level], table, operand());
        return table;
    }

    int unary(int depth) {
        if (depth >= kMaxDepth) fail();
        if (accept('~')) return ~unary(depth + 1) & kLutTableMask;
        if (accept('(')) {
            const int table = binary(kBinaryOperators.size() - 1, depth + 1);
            if (!accept(')')) fail();
            return table;
        }
        if (at_end()) fail();
        const std::size_t begin = pos_;
        while (pos_ < text_.size() && is_word_character(text_[pos_])) ++pos_;
        const std::string word(text_.substr(begin, pos_ - begin));
        if (word.size() == 1) {
            if (const std::size_t slot = kOperandNames.find(word.front()); slot != std::string_view::npos) {
                return operand_table(static_cast<int>(slot));
            }
        }
        // A number as C writes it: decimal, or hexadecimal after 0x.
        if (word.empty() || word.front() < '0' || word.front() > '9') fail();
        std::size_t parsed = 0;
        int table = -1;
        try {
            table = std::stoi(word, &parsed, 0);
        } catch (const std::exception &) {
            fail();
        }
        if (parsed != word.size() || table < 0 || table > kLutTableMask) fail();
        return table;
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

// The best known expression of one table. Expressions are compared by the number of two-input operators, then the
// number of complements, then the length of the text, then the text itself.
struct Expression {
    int operators = std::numeric_limits<int>::max();
    int complements = 0;
    // The operator that is applied last: one of `kBinaryOperators`, '~', or 0 for an operand or a constant.
    char top = 0;
    std::string text;

    bool known() const noexcept { return operators != std::numeric_limits<int>::max(); }
    bool is_binary() const noexcept { return top != 0 && top != '~'; }
};

constexpr std::size_t kTables = std::size_t{1} << kLutRows;

std::array<std::string, kTables> shortest_expressions() {
    std::array<Expression, kTables> best;
    for (int slot = 0; slot < kLutOperands; ++slot) {
        best[static_cast<std::size_t>(operand_table(slot))] = {
            .operators = 0, .text = std::string(1, kOperandNames[static_cast<std::size_t>(slot)])};
    }
    best[kLutTableFalse] = {.operators = 0, .text = "0x00"};
    best[kLutTableTrue] = {.operators = 0, .text = "0xff"};

    // An operand of `op` is put in parentheses unless it is a chain of the same operator; the complement takes
    // them around every two-input operator.
    const auto operand_length = [](const Expression &expression, char op) {
        const bool parentheses = op == '~' ? expression.is_binary() : expression.is_binary() && expression.top != op;
        return std::pair{expression.text.size() + (parentheses ? 2 : 0), parentheses};
    };
    const auto operand_text = [&](const Expression &expression, char op) {
        return operand_length(expression, op).second ? "(" + expression.text + ")" : expression.text;
    };

    // Every expression is built from the best expressions of its parts, so relaxing until nothing changes finds the
    // fewest operators for every table.
    for (bool changed = true; changed;) {
        changed = false;
        // Offers an expression for `table`; `text` is only called when the numbers alone do not rule it out.
        const auto offer = [&](int table, int operators, int complements, std::size_t length, char top,
                               const auto &text) {
            Expression &current = best[static_cast<std::size_t>(table)];
            const auto candidate = std::tuple{operators, complements, length};
            const auto incumbent = std::tuple{current.operators, current.complements, current.text.size()};
            if (candidate > incumbent) return;
            std::string spelled = text();
            if (candidate == incumbent && spelled >= current.text) return;
            current = {.operators = operators, .complements = complements, .top = top, .text = std::move(spelled)};
            changed = true;
        };
        for (std::size_t first = 0; first < kTables; ++first) {
            if (!best[first].known()) continue;
            // An expression never improves one of its own parts, so `left` and `right` stay what they are in `offer`.
            const Expression &left = best[first];
            offer(~static_cast<int>(first) & kLutTableMask, left.operators, left.complements + 1,
                  1 + operand_length(left, '~').first, '~', [&] { return "~" + operand_text(left, '~'); });
            for (std::size_t second = 0; second < kTables; ++second) {
                const Expression &right = best[second];
                if (!right.known()) continue;
                for (const char op : kBinaryOperators) {
                    const int table = apply_binary(op, static_cast<int>(first), static_cast<int>(second));
                    offer(table, left.operators + right.operators + 1, left.complements + right.complements,
                          operand_length(left, op).first + 3 + operand_length(right, op).first, op,
                          [&] { return operand_text(left, op) + " " + op + " " + operand_text(right, op); });
                }
            }
        }
    }

    std::array<std::string, kTables> expressions;
    for (std::size_t table = 0; table < kTables; ++table) expressions[table] = std::move(best[table].text);
    return expressions;
}

}  // namespace

int parse_lut_table(std::string_view text) {
    return TableParser(text).parse();
}

const std::string &lut_table_expression(int table) {
    static const std::array<std::string, kTables> expressions = shortest_expressions();
    if (table < 0 || table > kLutTableMask) throw std::runtime_error("Invalid lookup table");
    return expressions[static_cast<std::size_t>(table)];
}
