#pragma once

#include <chrono>
#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace cetp::slots {

/** Shared stopping budget across slot-scheduling solvers for fair wall-clock benchmarking. */
class SearchBudget {
public:
  explicit SearchBudget(std::optional<double> time_limit = std::nullopt) {
    set_time_limit(time_limit);
  }

  [[nodiscard]] auto time_limit() const noexcept -> std::optional<double> { return time_limit_; }

  void set_time_limit(std::optional<double> time_limit) {
    if (time_limit.has_value() && (!std::isfinite(*time_limit) || *time_limit <= 0.0)) {
      throw std::invalid_argument(
          std::format("SearchBudget.time_limit must be finite and positive (got: {})", *time_limit)
      );
    }
    time_limit_ = time_limit;
  }

private:
  std::optional<double> time_limit_;
};

/** Throws if an unbounded slot solver lacks both `time_limit` and a cancellation callback. */
inline void validate_stopping_condition(
    bool has_finite_limit,
    const SearchBudget& budget,
    bool has_callback,
    std::string_view parameter_label
) {
  if (!has_finite_limit && !budget.time_limit().has_value() && !has_callback) {
    throw std::invalid_argument(
        std::format(
            "{}=None requires SearchBudget.time_limit or a cancellation callback",
            parameter_label
        )
    );
  }
}

/** Monotonic wall-clock tracker started when a solver begins execution. */
class SearchClock {
public:
  explicit SearchClock(const SearchBudget& budget = SearchBudget{})
      : start_(std::chrono::steady_clock::now()),
        time_limit_(budget.time_limit()) {}

  [[nodiscard]] auto time_limit() const noexcept -> std::optional<double> { return time_limit_; }

  [[nodiscard]] auto elapsed_seconds() const noexcept -> double {
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(now - start_).count();
  }

  [[nodiscard]] auto is_expired() const noexcept -> bool {
    return time_limit_.has_value() && elapsed_seconds() >= *time_limit_;
  }

private:
  std::chrono::steady_clock::time_point start_;
  std::optional<double> time_limit_;
};

}  // namespace cetp::slots
