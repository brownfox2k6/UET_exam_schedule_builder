#pragma once

#include <cmath>
#include <format>
#include <optional>
#include <stdexcept>

#include "slots/param_validation.hpp"

namespace cetp::slots::aco {

class Params {
public:
  [[nodiscard]] auto num_iters() const noexcept -> std::optional<int> { return num_iters_; }
  [[nodiscard]] auto num_ants() const noexcept -> int { return num_ants_; }
  [[nodiscard]] auto alpha() const noexcept -> double { return alpha_; }
  [[nodiscard]] auto beta() const noexcept -> double { return beta_; }
  [[nodiscard]] auto rho() const noexcept -> double { return rho_; }
  [[nodiscard]] auto tau_min() const noexcept -> double { return tau_min_; }
  [[nodiscard]] auto tau_max() const noexcept -> double { return tau_max_; }
  [[nodiscard]] auto max_retries() const noexcept -> int { return max_retries_; }
  [[nodiscard]] auto num_workers() const noexcept -> int { return num_workers_; }
  [[nodiscard]] auto incumbent_prob() const noexcept -> double { return incumbent_prob_; }
  [[nodiscard]] auto stagnation_limit() const noexcept -> std::optional<int> {
    return stagnation_limit_;
  }
  [[nodiscard]] auto local_search_steps() const noexcept -> int { return local_search_steps_; }

  void set_num_iters(std::optional<int> num_iters) {
    require_optional_positive(num_iters, "ACO.num_iters");
    num_iters_ = num_iters;
  }

  void set_num_ants(int num_ants) {
    require_positive(num_ants, "ACO.num_ants");
    num_ants_ = num_ants;
  }

  void set_alpha(double alpha) {
    require_finite_non_negative(alpha, "ACO.alpha");
    alpha_ = alpha;
  }

  void set_beta(double beta) {
    require_finite_non_negative(beta, "ACO.beta");
    beta_ = beta;
  }

  void set_rho(double rho) {
    require_unit_interval(rho, "ACO.rho");
    rho_ = rho;
  }

  void set_tau_min(double tau_min) {
    if (!std::isfinite(tau_min) || tau_min <= 0.0 || tau_min >= tau_max_) {
      throw std::invalid_argument(
          std::format(
              "ACO.tau_min must be finite, positive, and below tau_max (got: {}, tau_max: {})",
              tau_min,
              tau_max_
          )
      );
    }
    tau_min_ = tau_min;
  }

  void set_tau_max(double tau_max) {
    if (!std::isfinite(tau_max) || tau_max <= tau_min_) {
      throw std::invalid_argument(
          std::format(
              "ACO.tau_max must be finite, positive, and above tau_min (got: {}, tau_min: {})",
              tau_max,
              tau_min_
          )
      );
    }
    tau_max_ = tau_max;
  }

  void set_tau_bounds(double tau_min, double tau_max) {
    if (!std::isfinite(tau_max) || !std::isfinite(tau_min) || tau_min <= 0.0
        || tau_min >= tau_max) {
      throw std::invalid_argument(
          std::format(
              "ACO bounds must satisfy 0 < tau_min < tau_max < INF (got: {}, {})",
              tau_min,
              tau_max
          )
      );
    }
    tau_min_ = tau_min;
    tau_max_ = tau_max;
  }

  void set_max_retries(int max_retries) {
    require_positive(max_retries, "ACO.max_retries");
    max_retries_ = max_retries;
  }

  void set_num_workers(int num_workers) {
    require_positive(num_workers, "ACO.num_workers");
    num_workers_ = num_workers;
  }

  void set_incumbent_prob(double incumbent_prob) {
    require_unit_interval(incumbent_prob, "ACO.incumbent_prob");
    incumbent_prob_ = incumbent_prob;
  }

  void set_stagnation_limit(std::optional<int> stagnation_limit) {
    require_optional_positive(stagnation_limit, "ACO.stagnation_limit");
    stagnation_limit_ = stagnation_limit;
  }

  void set_local_search_steps(int local_search_steps) {
    require_non_negative(local_search_steps, "ACO.local_search_steps");
    local_search_steps_ = local_search_steps;
  }

private:
  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iters_ = 100;   // Number of iterations (nullopt = budget-only)
  int num_ants_ = 10;                    // Number of ants used in each iteration
  double alpha_ = 1.0;                   // Pheromone importance in selection probability
  double beta_ = 2.0;                    // Heuristic importance in selection probability
  double rho_ = 0.1;                     // Pheromone evaporation rate for global update
  double tau_min_ = 0.01;                // Minimum pheromone trail limit
  double tau_max_ = 1.0;                 // Maximum pheromone trail limit
  int max_retries_ = 100;                // Max retries allowed to generate a feasible solution
  int num_workers_ = 1;                  // OpenMP thread limit across ant colony workers
  double incumbent_prob_ = 0.0;          // Probability of depositing on incumbent vs. iter-best
  std::optional<int> stagnation_limit_;  // Non-improving iterations before pheromone reset
  int local_search_steps_ = 0;           // Optional first-improvement LS steps on iter-best ant
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::aco
