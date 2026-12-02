#pragma once

#include <format>
#include <stdexcept>

#include "slots/move_probabilities.hpp"

namespace cetp::slots::tabu_search {

/** Hyperparameters controlling Tabu Search neighborhood sampling, memory tenure, and retries. */
class Params {
public:
  [[nodiscard]] auto num_iters() const noexcept -> int { return num_iters_; }
  [[nodiscard]] auto min_tenure() const noexcept -> int { return min_tenure_; }
  [[nodiscard]] auto max_tenure() const noexcept -> int { return max_tenure_; }
  [[nodiscard]] auto candidate_list_size() const noexcept -> int { return candidate_list_size_; }
  [[nodiscard]] auto prob_1_move() const noexcept -> double { return move_probs_.prob_1_move; }
  [[nodiscard]] auto prob_kempe() const noexcept -> double { return move_probs_.prob_kempe; }
  [[nodiscard]] auto max_retries() const noexcept -> int { return max_retries_; }

  void set_num_iters(int num_iters) {
    if (num_iters <= 0) {
      throw std::invalid_argument(
          std::format("Tabu.num_iters must be positive (got: {})", num_iters)
      );
    }
    num_iters_ = num_iters;
  }

  void set_min_tenure(int min_tenure) {
    if (min_tenure < 0 || min_tenure > max_tenure_) {
      throw std::invalid_argument(
          std::format(
              "Tabu.min_tenure must be non-negative and <= max_tenure (got: {}, max_tenure: {})",
              min_tenure,
              max_tenure_
          )
      );
    }
    min_tenure_ = min_tenure;
  }

  void set_max_tenure(int max_tenure) {
    if (max_tenure < min_tenure_) {
      throw std::invalid_argument(
          std::format(
              "Tabu.max_tenure must be >= min_tenure (got: {}, min_tenure: {})",
              max_tenure,
              min_tenure_
          )
      );
    }
    max_tenure_ = max_tenure;
  }

  void set_tenure_bounds(int min_tenure, int max_tenure) {
    if (min_tenure < 0 || min_tenure > max_tenure) {
      throw std::invalid_argument(
          std::format(
              "Tabu tenure bounds must satisfy 0 <= min_tenure <= max_tenure (got: {}, {})",
              min_tenure,
              max_tenure
          )
      );
    }
    min_tenure_ = min_tenure;
    max_tenure_ = max_tenure;
  }

  void set_candidate_list_size(int candidate_list_size) {
    if (candidate_list_size < 0) {
      throw std::invalid_argument(
          std::format(
              "Tabu.candidate_list_size must be non-negative (got: {})",
              candidate_list_size
          )
      );
    }
    candidate_list_size_ = candidate_list_size;
  }

  void set_prob_1_move(double prob_1_move) { move_probs_.set_prob_1_move(prob_1_move, "Tabu"); }

  void set_prob_kempe(double prob_kempe) { move_probs_.set_prob_kempe(prob_kempe, "Tabu"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probs_.set_both(prob_1_move, prob_kempe, "Tabu");
  }

  void set_max_retries(int max_retries) {
    if (max_retries <= 0) {
      throw std::invalid_argument(
          std::format("Tabu.max_retries must be positive (got: {})", max_retries)
      );
    }
    max_retries_ = max_retries;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  int num_iters_ = 500;           // Number of Tabu Search iterations
  int min_tenure_ = 7;            // Minimum tabu tenure in iterations
  int max_tenure_ = 15;           // Maximum tabu tenure in iterations
  int candidate_list_size_ = 64;  // Sampled candidates per step (0 = full 1-move neighborhood)
  MoveProbabilities move_probs_{.prob_1_move = 0.7, .prob_kempe = 0.15};
  int max_retries_ = 100;  // Maximum construction retries for initial feasible schedule
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::tabu_search
