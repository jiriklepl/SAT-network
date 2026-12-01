#pragma once

#include <string>
#include <string_view>

// A lookup table written as the logic expression that it computes, the way the PTX documentation of `lop3` derives
// the table of an operation. `a`, `b` and `c` stand for the three operands in the order in which they are written,
// and the operators are those of C with their precedence: `~`, then `&`, then `^`, then `|`.
//
// The table of an expression is the expression itself, evaluated over the tables of the operands (0xF0, 0xCC and
// 0xAA). A number therefore is an expression too: `0x96`, `a ^ b ^ c` and `0xF0 ^ 0xCC ^ 0xAA` are one table.

// The table of `text`. Throws std::runtime_error when `text` is not such an expression.
int parse_lut_table(std::string_view text);

// An expression for `table` with as few two-input operators as possible and, among those, as few complements.
// Different operators are never mixed without parentheses. The two constant tables are `0x00` and `0xff`.
const std::string &lut_table_expression(int table);
