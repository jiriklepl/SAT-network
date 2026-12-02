#pragma once

#include <format>
#include <ostream>
#include <utility>

// The verbosity from which a message is shown.
namespace log_level {
inline constexpr int kQuiet = 0;     // `--quiet`: nothing is shown
inline constexpr int kResult = 1;    // the default: what was built and how the run ended
inline constexpr int kProgress = 2;  // `--verbose`: the steps of the run
inline constexpr int kTrace = 3;     // `--verbose --verbose`: every solver check, batch and search round
}  // namespace log_level

class Logger {
public:
    explicit Logger(int verbosity, std::ostream &out);

    [[nodiscard]] bool enabled(int level) const;
    // Writes the message as a line if `level` is shown; it is only formatted then.
    template <typename... Args>
    void log(int level, std::format_string<Args...> format, Args &&...args) const {
        if (enabled(level)) std::println(*out_, format, std::forward<Args>(args)...);
    }

private:
    int verbosity_ = log_level::kResult;
    std::ostream *out_ = nullptr;
};

// Logs through `logger` if there is one.
template <typename... Args>
void log(const Logger *logger, int level, std::format_string<Args...> format, Args &&...args) {
    if (logger != nullptr) logger->log(level, format, std::forward<Args>(args)...);
}
