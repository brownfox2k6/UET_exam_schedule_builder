#pragma once

#include <string_view>
#include <variant>

#include "slots/core/search_budget.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "utils/exception.hpp"

namespace cetp::slots {

using TrajectoryParams = std::variant<
    local_search::Params,
    tabu_search::Params,
    simulated_annealing::Params,
    late_acceptance::Params,
    great_deluge::Params>;

/** Throws if `params` lacks a finite limit, `budget.time_limit`, and a cancellation callback. */
inline void validate_stopping(
    const TrajectoryParams& params,
    const SearchBudget& budget,
    bool has_callback
) {
  std::visit(
      [&budget, has_callback](const auto& typed_params) -> void {
        typed_params.validate_stopping(budget, has_callback);
      },
      params
  );
}

/** Throws if `params` lacks a finite internal self-stopping limit. */
inline void validate_self_stopping(const TrajectoryParams& params, std::string_view context_label) {
  std::visit(
      [context_label](const auto& typed_params) -> void {
        if (!typed_params.has_finite_stopping_limit()) {
          throw invalid_argument(
              "{} must define a finite self-stopping limit ({}=None)",
              context_label,
              typed_params.stopping_parameter_label()
          );
        }
      },
      params
  );
}

}  // namespace cetp::slots
