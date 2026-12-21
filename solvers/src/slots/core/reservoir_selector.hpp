#pragma once

#include <random>

#include "utils/random.hpp"

namespace cetp::slots {

/**
 * Tracks the minimum-score candidate seen so far with uniform reservoir tie-breaking anchored to
 * the first candidate in the current tie group (preventing drift across near-tie chains).
 */
class ReservoirMinSelector {
public:
  void reset() noexcept {
    anchor_score_ = 0.0;
    tie_count_ = 0;
  }

  [[nodiscard]] auto has_value() const noexcept -> bool { return tie_count_ > 0; }
  [[nodiscard]] auto anchor_score() const noexcept -> double { return anchor_score_; }

  void select_strictly_better(double score) noexcept {
    anchor_score_ = score;
    tie_count_ = 1;
  }

  /**
   * Considers `score` against the current anchor within `tolerance`, returning `true` when the
   * caller should replace its stored winner.
   */
  [[nodiscard]] auto consider(double score, double tolerance, std::mt19937& random_engine) noexcept
      -> bool {
    if (tie_count_ == 0 || score < (anchor_score_ - tolerance)) {
      select_strictly_better(score);
      return true;
    }
    if (score <= (anchor_score_ + tolerance)) {
      ++tie_count_;
      return random_int(random_engine, 0, tie_count_) == 0;
    }
    return false;
  }

private:
  double anchor_score_ = 0.0;
  int tie_count_ = 0;
};

}  // namespace cetp::slots
