#pragma once

#include <format>
#include <optional>
#include <stdexcept>

#include "slots/move_probabilities.hpp"

namespace cetp::slots::tabu_search {

/** Hyperparameters controlling Tabu Search neighborhood sampling and memory tenure. */
class Params {
public:
  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto min_tenure() const noexcept -> int { return min_tenure_; }
  [[nodiscard]] auto max_tenure() const noexcept -> int { return max_tenure_; }
  [[nodiscard]] auto candidate_list_size() const noexcept -> int { return candidate_list_size_; }
  [[nodiscard]] auto diversification_patience() const noexcept -> std::optional<int> {
    return diversification_patience_;
  }
  [[nodiscard]] auto reactive_tenure() const noexcept -> bool { return reactive_tenure_; }
  [[nodiscard]] auto move_probabilities() const noexcept -> const MoveProbabilities& {
    return move_probabilities_;
  }
  [[nodiscard]] auto prob_1_move() const noexcept -> double {
    return move_probabilities_.prob_1_move;
  }
  [[nodiscard]] auto prob_kempe() const noexcept -> double {
    return move_probabilities_.prob_kempe;
  }
  [[nodiscard]] auto guided_prob() const noexcept -> double {
    return move_probabilities_.guided_prob;
  }

  void set_num_iters(std::optional<int> num_iters) {
    if (num_iters.has_value() && *num_iters < 0) {
      throw std::invalid_argument(
          std::format("Tabu.num_iters must be non-negative or None (got: {})", *num_iters)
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

  void set_diversification_patience(std::optional<int> diversification_patience) {
    if (diversification_patience.has_value() && *diversification_patience <= 0) {
      throw std::invalid_argument(
          std::format(
              "Tabu.diversification_patience must be positive or None (got: {})",
              *diversification_patience
          )
      );
    }
    diversification_patience_ = diversification_patience;
  }

  void set_reactive_tenure(bool reactive_tenure) noexcept { reactive_tenure_ = reactive_tenure; }

  void set_prob_1_move(double prob_1_move) {
    move_probabilities_.set_prob_1_move(prob_1_move, "Tabu");
  }

  void set_prob_kempe(double prob_kempe) { move_probabilities_.set_prob_kempe(prob_kempe, "Tabu"); }

  void set_move_probs(double prob_1_move, double prob_kempe) {
    move_probabilities_.set_both(prob_1_move, prob_kempe, "Tabu");
  }

  void set_guided_prob(double guided_prob) {
    move_probabilities_.set_guided_prob(guided_prob, "Tabu");
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 500;  // Number of Tabu Search iterations (nullopt = budget-only)
  int min_tenure_ = 7;                  // Minimum tabu tenure in iterations
  int max_tenure_ = 15;                 // Maximum tabu tenure in iterations
  int candidate_list_size_ = 64;        // Sampled candidates per step (0 = full 1-move)
  std::optional<int> diversification_patience_;  // Non-improving steps before restart/perturbation
  bool reactive_tenure_ = false;                 // Adapt tabu tenure when cycles are detected
  MoveProbabilities move_probabilities_{.prob_1_move = 0.7, .prob_kempe = 0.15};
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::tabu_search
