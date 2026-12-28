#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "bindings/common.hpp"
#include "bindings/register.hpp"
#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "slots/aco/ant_colony.hpp"
#include "slots/aco/params.hpp"
#include "slots/constructive/dsatur/dsatur.hpp"
#include "slots/constructive/dsatur/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "slots/trajectory/params.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "slots/trajectory/trajectory_improver.hpp"
#include "utils/limits.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::bindings {
namespace {

using nb::literals::operator""_a;

namespace aco = slots::aco;
namespace dsatur = slots::dsatur;
namespace great_deluge = slots::great_deluge;
namespace late_acceptance = slots::late_acceptance;
namespace local_search = slots::local_search;
namespace simulated_annealing = slots::simulated_annealing;
namespace tabu_search = slots::tabu_search;

auto progress_point_fields(const slots::ProgressPoint& point, bool json_safe) -> nb::dict {
  nb::dict fields;
  fields["elapsed_seconds"] = to_python_double(point.elapsed_seconds, json_safe);
  fields["penalty"] = to_python_double(point.penalty, json_safe);
  return fields;
}

auto slot_result_fields(const slots::SlotResult& self, bool json_safe) -> nb::dict {
  nb::dict fields;
  fields["is_found"] = self.is_found();
  fields["schedule"] = nb::cast(self.schedule);
  fields["penalty"] = to_python_double(self.penalty, json_safe);
  fields["proximity_penalty"] = to_python_double(self.proximity_penalty, json_safe);
  fields["high_load_penalty"] = to_python_double(self.high_load_penalty, json_safe);
  fields["elapsed_seconds"] = to_python_double(self.elapsed_seconds, json_safe);
  fields["iterations"] = self.iterations;
  fields["is_stopped_early"] = self.is_stopped_early;
  if (json_safe) {
    nb::list history;
    for (const slots::ProgressPoint& point : self.history) {
      history.append(progress_point_fields(point, true));
    }
    fields["history"] = std::move(history);
  } else {
    fields["history"] = nb::cast(self.history);
  }
  return fields;
}

auto make_progress_callback(const nb::object& python_callback) -> slots::SlotProgressCallback {
  if (python_callback.is_none()) {
    return {};
  }
  if (!nb::isinstance<nb::callable>(python_callback)) {
    throw nb::type_error("callback must be callable or None");
  }
  return [python_callback](
             int64_t iteration, double elapsed_seconds, double incumbent_penalty
         ) -> bool {
    const nb::gil_scoped_acquire acquire;
    const nb::object result = python_callback(iteration, elapsed_seconds, incumbent_penalty);
    return result.is_none() || nb::cast<bool>(result);
  };
}

template <typename SolverFunction>
auto run_with_progress_callback(const nb::object& python_callback, SolverFunction&& solver_function)
    -> slots::SlotResult {
  // Construct callback while GIL is held so `release` re-acquires GIL before destruction.
  const slots::SlotProgressCallback callback = make_progress_callback(python_callback);
  const nb::gil_scoped_release release;
  return std::forward<SolverFunction>(solver_function)(callback);
}

template <typename Params>
void bind_stopping_validator(nb::module_& module) {
  module.def(
      "validate_stopping",
      [](const Params& params, const slots::SearchBudget& budget, bool has_callback) -> void {
        params.validate_stopping(budget, has_callback);
      },
      "params"_a,
      "budget"_a = slots::SearchBudget(),
      "has_callback"_a = false
  );
}

template <typename Params, typename SolveFunction, typename ParamsArg>
void bind_slot_constructor(
    nb::module_& module,
    SolveFunction solve_function,
    ParamsArg&& params_arg
) {
  module.def(
      "construct_slots",
      [solve_function](
          const ProblemData& problem,
          Params params,
          evaluation::Params evaluation_params,
          slots::SearchBudget budget,
          uint64_t base_seed,
          const nb::object& python_callback
      ) -> slots::SlotResult {
        return run_with_progress_callback(
            python_callback, [&](const slots::SlotProgressCallback& callback) -> slots::SlotResult {
              return solve_function(
                  problem, params, evaluation_params, budget, base_seed, callback
              );
            }
        );
      },
      "problem"_a,
      std::forward<ParamsArg>(params_arg),
      "evaluation_params"_a = evaluation::Params{},
      nb::kw_only(),
      "budget"_a = slots::SearchBudget(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      "callback"_a = nb::none()
  );
  bind_stopping_validator<Params>(module);
}

template <typename Params, typename ExtraFields>
auto bind_trajectory_params_class(nb::module_& module, const char* name, ExtraFields extra_fields)
    -> nb::class_<Params> {
  auto to_dict = [extra_fields = std::move(extra_fields)](const Params& self) -> nb::dict {
    nb::dict result = extra_fields(self);
    result["weight_1_move"] = self.weight_1_move();
    result["weight_2_swap"] = self.weight_2_swap();
    result["weight_kempe"] = self.weight_kempe();
    return result;
  };
  auto bound = bind_params_class<Params>(module, name, std::move(to_dict));
  bound.def_prop_rw("weight_1_move", &Params::weight_1_move, &Params::set_weight_1_move)
      .def_prop_rw("weight_2_swap", &Params::weight_2_swap, &Params::set_weight_2_swap)
      .def_prop_rw("weight_kempe", &Params::weight_kempe, &Params::set_weight_kempe)
      .def(
          "set_move_weights",
          // NOLINTBEGIN(bugprone-easily-swappable-parameters)
          [](Params& self, double weight_1_move, double weight_2_swap, double weight_kempe)
              -> void {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            self.set_move_weights({
                .weight_1_move = weight_1_move,
                .weight_2_swap = weight_2_swap,
                .weight_kempe = weight_kempe,
            });
          },
          "weight_1_move"_a,
          "weight_2_swap"_a,
          "weight_kempe"_a
      );
  return bound;
}

template <typename Params, typename ExtraFields>
auto bind_iteration_trajectory_params_class(
    nb::module_& module,
    const char* name,
    ExtraFields extra_fields
) -> nb::class_<Params> {
  auto with_iterations = [extra_fields = std::move(extra_fields)](const Params& self) -> nb::dict {
    nb::dict result;
    result["num_iterations"] = self.num_iterations();
    extra_fields(self, result);
    return result;
  };
  auto bound = bind_trajectory_params_class<Params>(module, name, std::move(with_iterations));
  bound.def_prop_rw("num_iterations", &Params::num_iterations, &Params::set_num_iterations);
  return bound;
}

void bind_search_budget(nb::module_& module) {
  using Budget = slots::SearchBudget;
  const Budget defaults;
  bind_params_class<Budget>(
      module,
      "SearchBudget",
      [](const Budget& self) -> nb::dict {
        nb::dict result;
        result["time_limit"] = self.time_limit();
        return result;
      }
  )
      .def(nb::init<std::optional<double>>(), "time_limit"_a = defaults.time_limit())
      .def_prop_rw("time_limit", &Budget::time_limit, &Budget::set_time_limit);
}

void bind_dsatur_params(nb::module_& module) {
  using Params = dsatur::Params;
  const Params defaults;
  bind_params_class<Params>(
      module,
      "DsaturConstruction",
      [](const Params& self) -> nb::dict {
        nb::dict result;
        result["candidate_list_size"] = self.candidate_list_size();
        result["max_retries"] = self.max_retries();
        return result;
      }
  )
      .def(
          nb::new_([](int candidate_list_size, std::optional<int> max_retries) -> Params {
            Params params;
            params.set_candidate_list_size(candidate_list_size);
            params.set_max_retries(max_retries);
            return params;
          }),
          "candidate_list_size"_a = defaults.candidate_list_size(),
          "max_retries"_a = defaults.max_retries()
      )
      .def_prop_rw(
          "candidate_list_size", &Params::candidate_list_size, &Params::set_candidate_list_size
      )
      .def_prop_rw("max_retries", &Params::max_retries, &Params::set_max_retries);
}

auto intensifier_to_object(const aco::IntensifierParams& intensifier) -> nb::object {
  if (!intensifier.has_value()) {
    return nb::none();
  }
  return std::visit(
      [](const auto& params) -> nb::object {
        const nb::object bound_params = nb::cast(params);
        nb::dict result;
        result["type"] = bound_params.type().attr("__name__");
        result["params"] = bound_params.attr("to_dict")();
        return result;
      },
      *intensifier
  );
}

void bind_aco_params(nb::module_& module) {
  using Params = aco::Params;
  const Params defaults;
  bind_params_class<Params>(
      module,
      "AntColonyOptimization",
      [](const Params& self) -> nb::dict {
        nb::dict result;
        result["num_iterations"] = self.num_iterations();
        result["num_ants"] = self.num_ants();
        result["alpha"] = self.alpha();
        result["beta"] = self.beta();
        result["heuristic_smoothing"] = self.heuristic_smoothing();
        result["rho"] = self.rho();
        result["tau_min"] = self.tau_min();
        result["tau_max"] = self.tau_max();
        result["max_retries"] = self.max_retries();
        result["num_workers"] = self.num_workers();
        result["intensifier"] = intensifier_to_object(self.intensifier());
        return result;
      }
  )
      .def(
          // NOLINTBEGIN(bugprone-easily-swappable-parameters)
          nb::new_(
              [](std::optional<int> num_iterations,
                 int num_ants,
                 double alpha,
                 double beta,
                 double rho,
                 double tau_min,
                 double tau_max,
                 int max_retries,
                 int num_workers,
                 double heuristic_smoothing,
                 const aco::IntensifierParams& intensifier) -> Params {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                Params params;
                params.set_num_iterations(num_iterations);
                params.set_num_ants(num_ants);
                params.set_alpha(alpha);
                params.set_beta(beta);
                params.set_rho(rho);
                params.set_tau_bounds(tau_min, tau_max);
                params.set_max_retries(max_retries);
                params.set_num_workers(num_workers);
                params.set_heuristic_smoothing(heuristic_smoothing);
                params.set_intensifier(intensifier);
                return params;
              }
          ),
          "num_iterations"_a = defaults.num_iterations(),
          "num_ants"_a = defaults.num_ants(),
          "alpha"_a = defaults.alpha(),
          "beta"_a = defaults.beta(),
          "rho"_a = defaults.rho(),
          "tau_min"_a = defaults.tau_min(),
          "tau_max"_a = defaults.tau_max(),
          "max_retries"_a = defaults.max_retries(),
          "num_workers"_a = defaults.num_workers(),
          "heuristic_smoothing"_a = defaults.heuristic_smoothing(),
          "intensifier"_a = defaults.intensifier()
      )
      .def_prop_rw("num_iterations", &Params::num_iterations, &Params::set_num_iterations)
      .def_prop_rw("num_ants", &Params::num_ants, &Params::set_num_ants)
      .def_prop_rw("alpha", &Params::alpha, &Params::set_alpha)
      .def_prop_rw("beta", &Params::beta, &Params::set_beta)
      .def_prop_rw(
          "heuristic_smoothing", &Params::heuristic_smoothing, &Params::set_heuristic_smoothing
      )
      .def_prop_rw("rho", &Params::rho, &Params::set_rho)
      .def_prop_rw("tau_min", &Params::tau_min, &Params::set_tau_min)
      .def_prop_rw("tau_max", &Params::tau_max, &Params::set_tau_max)
      .def_prop_rw("max_retries", &Params::max_retries, &Params::set_max_retries)
      .def_prop_rw("num_workers", &Params::num_workers, &Params::set_num_workers)
      .def_prop_rw("intensifier", &Params::intensifier, &Params::set_intensifier)
      .def("set_tau_bounds", &Params::set_tau_bounds, "tau_min"_a, "tau_max"_a);
}

void bind_local_search_params(nb::module_& module) {
  using Params = local_search::Params;
  const Params defaults;
  bind_trajectory_params_class<Params>(
      module,
      "LocalSearch",
      [](const Params& self) -> nb::dict {
        nb::dict result;
        result["max_improvements"] = self.max_improvements();
        result["patience"] = self.patience();
        return result;
      }
  )
      .def(
          // NOLINTBEGIN(bugprone-easily-swappable-parameters)
          nb::new_(
              [](double weight_1_move,
                 double weight_2_swap,
                 double weight_kempe,
                 std::optional<int> max_improvements,
                 std::optional<int> patience) -> Params {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                Params params;
                params.set_move_weights({
                    .weight_1_move = weight_1_move,
                    .weight_2_swap = weight_2_swap,
                    .weight_kempe = weight_kempe,
                });
                params.set_max_improvements(max_improvements);
                params.set_patience(patience);
                return params;
              }
          ),
          "weight_1_move"_a = defaults.weight_1_move(),
          "weight_2_swap"_a = defaults.weight_2_swap(),
          "weight_kempe"_a = defaults.weight_kempe(),
          "max_improvements"_a = defaults.max_improvements(),
          "patience"_a = defaults.patience()
      )
      .def_prop_rw("max_improvements", &Params::max_improvements, &Params::set_max_improvements)
      .def_prop_rw("patience", &Params::patience, &Params::set_patience);
}

void bind_tabu_search_params(nb::module_& module) {
  using Params = tabu_search::Params;
  const Params defaults;
  bind_iteration_trajectory_params_class<Params>(
      module,
      "TabuSearch",
      [](const Params& self, nb::dict& result) -> void {
        result["min_tenure"] = self.min_tenure();
        result["max_tenure"] = self.max_tenure();
        result["candidate_list_size"] = self.candidate_list_size();
      }
  )
      .def(
          // NOLINTBEGIN(bugprone-easily-swappable-parameters)
          nb::new_(
              [](std::optional<int> num_iterations,
                 int min_tenure,
                 int max_tenure,
                 int candidate_list_size,
                 double weight_1_move,
                 double weight_2_swap,
                 double weight_kempe) -> Params {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                Params params;
                params.set_num_iterations(num_iterations);
                params.set_tenure_bounds(min_tenure, max_tenure);
                params.set_candidate_list_size(candidate_list_size);
                params.set_move_weights({
                    .weight_1_move = weight_1_move,
                    .weight_2_swap = weight_2_swap,
                    .weight_kempe = weight_kempe,
                });
                return params;
              }
          ),
          "num_iterations"_a = defaults.num_iterations(),
          "min_tenure"_a = defaults.min_tenure(),
          "max_tenure"_a = defaults.max_tenure(),
          "candidate_list_size"_a = defaults.candidate_list_size(),
          "weight_1_move"_a = defaults.weight_1_move(),
          "weight_2_swap"_a = defaults.weight_2_swap(),
          "weight_kempe"_a = defaults.weight_kempe()
      )
      .def_prop_rw("min_tenure", &Params::min_tenure, &Params::set_min_tenure)
      .def_prop_rw("max_tenure", &Params::max_tenure, &Params::set_max_tenure)
      .def_prop_rw(
          "candidate_list_size", &Params::candidate_list_size, &Params::set_candidate_list_size
      )
      .def("set_tenure_bounds", &Params::set_tenure_bounds, "min_tenure"_a, "max_tenure"_a);
}

void bind_simulated_annealing_params(nb::module_& module) {
  using Params = simulated_annealing::Params;
  const Params defaults;
  bind_iteration_trajectory_params_class<Params>(
      module,
      "SimulatedAnnealing",
      [](const Params& self, nb::dict& result) -> void {
        result["initial_temperature"] = self.initial_temperature();
        result["cooling_rate"] = self.cooling_rate();
        result["min_temperature"] = self.min_temperature();
      }
  )
      .def(
          // NOLINTBEGIN(bugprone-easily-swappable-parameters)
          nb::new_(
              [](std::optional<int> num_iterations,
                 double initial_temperature,
                 std::optional<double> cooling_rate,
                 double min_temperature,
                 double weight_1_move,
                 double weight_2_swap,
                 double weight_kempe) -> Params {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                Params params;
                params.set_num_iterations(num_iterations);
                params.set_temperature_bounds(min_temperature, initial_temperature);
                params.set_cooling_rate(cooling_rate);
                params.set_move_weights({
                    .weight_1_move = weight_1_move,
                    .weight_2_swap = weight_2_swap,
                    .weight_kempe = weight_kempe,
                });
                return params;
              }
          ),
          "num_iterations"_a = defaults.num_iterations(),
          "initial_temperature"_a = defaults.initial_temperature(),
          "cooling_rate"_a = defaults.cooling_rate(),
          "min_temperature"_a = defaults.min_temperature(),
          "weight_1_move"_a = defaults.weight_1_move(),
          "weight_2_swap"_a = defaults.weight_2_swap(),
          "weight_kempe"_a = defaults.weight_kempe()
      )
      .def_prop_rw(
          "initial_temperature", &Params::initial_temperature, &Params::set_initial_temperature
      )
      .def_prop_rw("cooling_rate", &Params::cooling_rate, &Params::set_cooling_rate)
      .def_prop_rw("min_temperature", &Params::min_temperature, &Params::set_min_temperature)
      .def(
          "set_temperature_bounds",
          &Params::set_temperature_bounds,
          "min_temperature"_a,
          "initial_temperature"_a
      );
}

void bind_late_acceptance_params(nb::module_& module) {
  using Params = late_acceptance::Params;
  const Params defaults;
  bind_iteration_trajectory_params_class<Params>(
      module,
      "LateAcceptance",
      [](const Params& self, nb::dict& result) -> void {
        result["history_length"] = self.history_length();
      }
  )
      .def(
          // NOLINTBEGIN(bugprone-easily-swappable-parameters)
          nb::new_(
              [](std::optional<int> num_iterations,
                 int history_length,
                 double weight_1_move,
                 double weight_2_swap,
                 double weight_kempe) -> Params {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                Params params;
                params.set_num_iterations(num_iterations);
                params.set_history_length(history_length);
                params.set_move_weights({
                    .weight_1_move = weight_1_move,
                    .weight_2_swap = weight_2_swap,
                    .weight_kempe = weight_kempe,
                });
                return params;
              }
          ),
          "num_iterations"_a = defaults.num_iterations(),
          "history_length"_a = defaults.history_length(),
          "weight_1_move"_a = defaults.weight_1_move(),
          "weight_2_swap"_a = defaults.weight_2_swap(),
          "weight_kempe"_a = defaults.weight_kempe()
      )
      .def_prop_rw("history_length", &Params::history_length, &Params::set_history_length);
}

void bind_great_deluge_params(nb::module_& module) {
  using Params = great_deluge::Params;
  const Params defaults;
  bind_iteration_trajectory_params_class<Params>(
      module,
      "GreatDeluge",
      [](const Params& self, nb::dict& result) -> void {
        result["initial_level_factor"] = self.initial_level_factor();
      }
  )
      .def(
          // NOLINTBEGIN(bugprone-easily-swappable-parameters)
          nb::new_(
              [](std::optional<int> num_iterations,
                 double initial_level_factor,
                 double weight_1_move,
                 double weight_2_swap,
                 double weight_kempe) -> Params {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                Params params;
                params.set_num_iterations(num_iterations);
                params.set_initial_level_factor(initial_level_factor);
                params.set_move_weights({
                    .weight_1_move = weight_1_move,
                    .weight_2_swap = weight_2_swap,
                    .weight_kempe = weight_kempe,
                });
                return params;
              }
          ),
          "num_iterations"_a = defaults.num_iterations(),
          "initial_level_factor"_a = defaults.initial_level_factor(),
          "weight_1_move"_a = defaults.weight_1_move(),
          "weight_2_swap"_a = defaults.weight_2_swap(),
          "weight_kempe"_a = defaults.weight_kempe()
      )
      .def_prop_rw(
          "initial_level_factor", &Params::initial_level_factor, &Params::set_initial_level_factor
      );
}

/** Input fields for constructing a `SlotResult` with optional penalty decomposition. */
struct SlotResultInput {
  Schedule schedule;
  double penalty = INF;
  double elapsed_seconds = 0.0;
  int64_t iterations = 0;
  bool is_stopped_early = false;
  Vector<slots::ProgressPoint> history;
  std::optional<double> proximity_penalty;
  std::optional<double> high_load_penalty;
};

/**
 * Constructs a `SlotResult`, resolving omitted `proximity_penalty` / `high_load_penalty` terms so
 * finite schedules satisfy `proximity_penalty + high_load_penalty == penalty` and unfound
 * (`INF`) schedules keep both terms at `INF`.
 */
[[nodiscard]] auto make_slot_result(SlotResultInput input) -> slots::SlotResult {
  const bool infinite = std::isinf(input.penalty);
  const auto complement = [&](double term) -> double {
    return infinite ? INF : input.penalty - term;
  };
  const double resolved_proximity = input.proximity_penalty.value_or(
      input.high_load_penalty.transform(complement).value_or(infinite ? INF : input.penalty)
  );
  const double resolved_high_load = input.high_load_penalty.value_or(
      input.proximity_penalty.transform(complement).value_or(infinite ? INF : 0.0)
  );
  return {
      .schedule = std::move(input.schedule),
      .penalty = input.penalty,
      .proximity_penalty = resolved_proximity,
      .high_load_penalty = resolved_high_load,
      .elapsed_seconds = input.elapsed_seconds,
      .iterations = input.iterations,
      .is_stopped_early = input.is_stopped_early,
      .history = std::move(input.history),
  };
}

void bind_slot_results(nb::module_& module) {
  using ProgressPoint = slots::ProgressPoint;
  auto progress_point = nb::class_<ProgressPoint>(module, "ProgressPoint");
  progress_point.def(nb::init<double, double>(), "elapsed_seconds"_a = 0.0, "penalty"_a = INF)
      .def_ro("elapsed_seconds", &ProgressPoint::elapsed_seconds)
      .def_ro("penalty", &ProgressPoint::penalty);
  bind_result_serialization(progress_point, "ProgressPoint", &progress_point_fields);

  using SlotResult = slots::SlotResult;
  auto slot_result = nb::class_<SlotResult>(module, "SlotResult");
  slot_result
      .def(
          nb::new_(
              [](Schedule schedule,
                 double penalty,
                 double elapsed_seconds,
                 int64_t iterations,
                 bool is_stopped_early,
                 Vector<ProgressPoint> history,
                 std::optional<double> proximity_penalty,
                 std::optional<double> high_load_penalty) -> SlotResult {
                return make_slot_result({
                    .schedule = std::move(schedule),
                    .penalty = penalty,
                    .elapsed_seconds = elapsed_seconds,
                    .iterations = iterations,
                    .is_stopped_early = is_stopped_early,
                    .history = std::move(history),
                    .proximity_penalty = proximity_penalty,
                    .high_load_penalty = high_load_penalty,
                });
              }
          ),
          "schedule"_a = Schedule{},
          "penalty"_a = INF,
          "elapsed_seconds"_a = 0.0,
          "iterations"_a = int64_t{0},
          "is_stopped_early"_a = false,
          "history"_a = Vector<ProgressPoint>{},
          "proximity_penalty"_a = std::nullopt,
          "high_load_penalty"_a = std::nullopt
      )
      .def_prop_ro("is_found", &SlotResult::is_found)
      .def_ro("schedule", &SlotResult::schedule)
      .def_ro("penalty", &SlotResult::penalty)
      .def_ro("proximity_penalty", &SlotResult::proximity_penalty)
      .def_ro("high_load_penalty", &SlotResult::high_load_penalty)
      .def_ro("elapsed_seconds", &SlotResult::elapsed_seconds)
      .def_ro("iterations", &SlotResult::iterations)
      .def_ro("is_stopped_early", &SlotResult::is_stopped_early)
      .def_ro("history", &SlotResult::history);
  bind_result_serialization(slot_result, "SlotResult", &slot_result_fields);
}

}  // namespace

void bind_slots(nb::module_& module) {
  bind_search_budget(module);
  bind_dsatur_params(module);
  bind_local_search_params(module);
  bind_tabu_search_params(module);
  bind_simulated_annealing_params(module);
  bind_late_acceptance_params(module);
  bind_great_deluge_params(module);
  // Registered after all 5 trajectory param classes so `intensifier` default value binds cleanly.
  bind_aco_params(module);
  bind_slot_results(module);

  bind_slot_constructor<dsatur::Params>(
      module, &dsatur::solve, "constructor_params"_a = dsatur::Params{}
  );
  bind_slot_constructor<aco::Params>(module, &aco::solve, "constructor_params"_a);

  module.def(
      "improve_slots",
      [](const ProblemData& problem,
         const Schedule& schedule,
         const slots::TrajectoryParams& improver_params,
         evaluation::Params evaluation_params,
         slots::SearchBudget budget,
         uint64_t base_seed,
         const nb::object& python_callback) -> slots::SlotResult {
        return run_with_progress_callback(
            python_callback, [&](const slots::SlotProgressCallback& callback) -> slots::SlotResult {
              return slots::improve_slots(
                  problem, schedule, improver_params, evaluation_params, budget, base_seed, callback
              );
            }
        );
      },
      "problem"_a,
      "schedule"_a,
      "improver_params"_a = slots::TrajectoryParams{local_search::Params{}},
      "evaluation_params"_a = evaluation::Params{},
      nb::kw_only(),
      "budget"_a = slots::SearchBudget(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      "callback"_a = nb::none()
  );
  module.def(
      "validate_stopping",
      &slots::validate_stopping,
      "params"_a,
      "budget"_a = slots::SearchBudget(),
      "has_callback"_a = false
  );
}

}  // namespace cetp::bindings
