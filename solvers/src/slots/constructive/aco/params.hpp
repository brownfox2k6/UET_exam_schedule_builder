#pragma once

#include <optional>
#include <stdexcept>
#include <type_traits>
#include <variant>

#include "slots/core/search_budget.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "utils/exception.hpp"
#include "utils/param_validation.hpp"

namespace cetp::slots::aco {

using IntensifierParams = std::variant<
    std::monostate,
    local_search::Params,
    tabu_search::Params,
    simulated_annealing::Params,
    late_acceptance::Params,
    great_deluge::Params>;

class Params {
public:
  [[nodiscard]] auto num_iterations() const noexcept -> std::optional<int> {
    return num_iterations_;
  }
  [[nodiscard]] auto num_ants() const noexcept -> int { return num_ants_; }
  [[nodiscard]] auto alpha() const noexcept -> double { return alpha_; }
  [[nodiscard]] auto beta() const noexcept -> double { return beta_; }
  [[nodiscard]] auto heuristic_smoothing() const noexcept -> double { return heuristic_smoothing_; }
  [[nodiscard]] auto rho() const noexcept -> double { return rho_; }
  [[nodiscard]] auto tau_min() const noexcept -> double { return tau_min_; }
  [[nodiscard]] auto tau_max() const noexcept -> double { return tau_max_; }
  [[nodiscard]] auto max_retries() const noexcept -> int { return max_retries_; }
  [[nodiscard]] auto num_workers() const noexcept -> int { return num_workers_; }
  [[nodiscard]] auto has_intensifier() const noexcept -> bool {
    return !std::holds_alternative<std::monostate>(intensifier_);
  }
  [[nodiscard]] auto intensifier() const noexcept -> const IntensifierParams& {
    return intensifier_;
  }

  void set_num_iterations(std::optional<int> num_iterations) {
    require_optional_positive(num_iterations, "ACO.num_iterations");
    num_iterations_ = num_iterations;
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

  void set_heuristic_smoothing(double heuristic_smoothing) {
    require_finite_positive(heuristic_smoothing, "ACO.heuristic_smoothing");
    heuristic_smoothing_ = heuristic_smoothing;
  }

  void set_rho(double rho) {
    require_unit_interval(rho, "ACO.rho");
    rho_ = rho;
  }

  void set_tau_min(double tau_min) { set_tau_bounds(tau_min, tau_max_); }

  void set_tau_max(double tau_max) { set_tau_bounds(tau_min_, tau_max); }

  void set_tau_bounds(double tau_min, double tau_max) {
    require_positive_bounds(tau_min, tau_max, TAU_BOUNDS);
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

  void set_intensifier(const IntensifierParams& intensifier) noexcept {
    intensifier_ = intensifier;
  }

  void validate_stopping(const SearchBudget& budget, bool has_callback) const {
    validate_stopping_condition(
        num_iterations_.has_value(), budget, has_callback, "ACO.num_iterations"
    );
    if (!has_intensifier()) {
      return;
    }
    try {
      std::visit(
          [](const auto& intensifier_params) -> void {
            using ParamsType = std::decay_t<decltype(intensifier_params)>;
            if constexpr (!std::is_same_v<ParamsType, std::monostate>) {
              intensifier_params.validate_stopping(SearchBudget{}, false);
            }
          },
          intensifier_
      );
    } catch (const std::invalid_argument& error) {
      throw invalid_argument(
          "ACO.intensifier must define a finite self-stopping limit ({})", error.what()
      );
    }
  }

  friend auto operator==(const Params&, const Params&) noexcept -> bool = default;

private:
  static constexpr BoundsConstraint TAU_BOUNDS{
      .owner_label = "ACO",
      .lower_name = "tau_min",
      .upper_name = "tau_max",
      .strict_upper = true,
  };

  // NOLINTBEGIN(*-magic-numbers)
  std::optional<int> num_iterations_ = 100;  // Number of iterations (nullopt = budget-only)
  int num_ants_ = 10;                        // Number of ants used in each iteration
  double alpha_ = 1.0;                       // Pheromone importance in selection probability
  double beta_ = 2.0;                        // Heuristic importance in selection probability
  double heuristic_smoothing_ = 0.1;         // Smoothing epsilon in (epsilon + delta_tilde)^-1
  double rho_ = 0.1;                         // Pheromone evaporation rate for global update
  double tau_min_ = 0.01;                    // Minimum pheromone trail limit
  double tau_max_ = 1.0;                     // Maximum pheromone trail limit
  int max_retries_ = 100;                    // Max retries allowed to generate a feasible solution
  int num_workers_ = 1;                      // OpenMP thread limit across ant colony workers
  IntensifierParams intensifier_;
  // NOLINTEND(*-magic-numbers)
};

}  // namespace cetp::slots::aco
