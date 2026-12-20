#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/nb_defs.h>
#include <nanobind/stl/detail/nb_list.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "domain/exam.hpp"
#include "domain/problem_data.hpp"
#include "domain/room.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "rooms/params.hpp"
#include "rooms/room_allocator.hpp"
#include "rooms/room_assignment.hpp"
#include "rooms/room_diagnostics.hpp"
#include "slots/constructive/aco/ant_colony.hpp"
#include "slots/constructive/aco/params.hpp"
#include "slots/constructive/dsatur/dsatur.hpp"
#include "slots/constructive/dsatur/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
#include "slots/core/slot_state.hpp"
#include "slots/trajectory/great_deluge/great_deluge.hpp"
#include "slots/trajectory/great_deluge/params.hpp"
#include "slots/trajectory/late_acceptance/late_acceptance.hpp"
#include "slots/trajectory/late_acceptance/params.hpp"
#include "slots/trajectory/local_search/local_search.hpp"
#include "slots/trajectory/local_search/params.hpp"
#include "slots/trajectory/simulated_annealing/params.hpp"
#include "slots/trajectory/simulated_annealing/simulated_annealing.hpp"
#include "slots/trajectory/tabu_search/params.hpp"
#include "slots/trajectory/tabu_search/tabu_search.hpp"
#include "utils/exception.hpp"
#include "utils/jagged_array.hpp"
#include "utils/random.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

/** Converts Python sequences/lists directly to and from `Vector` (avoid `std::vector`). */
template <typename Type, typename Allocator>
struct type_caster<Vector<Type, Allocator>> : list_caster<Vector<Type, Allocator>, Type> {};

/** Converts read-only `Span<const Type>` views directly to Python `list[Type]`. */
template <typename Type>
struct type_caster<Span<const Type>> : list_caster<Span<const Type>, Type> {};

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

namespace nb = nanobind;

namespace {

using nb::literals::operator""_a;

namespace evaluation = cetp::evaluation;
namespace rooms = cetp::rooms;
namespace slots = cetp::slots;
namespace aco = slots::aco;
namespace great_deluge = slots::great_deluge;
namespace late_acceptance = slots::late_acceptance;
namespace local_search = slots::local_search;
namespace simulated_annealing = slots::simulated_annealing;
namespace tabu_search = slots::tabu_search;

auto finite_or_none(double value) -> nb::object {
  return std::isfinite(value) ? nb::cast(value) : nb::none();
}

auto status_name(rooms::RoomAssignmentStatus status) noexcept -> const char* {
  switch (status) {
  case rooms::RoomAssignmentStatus::OPTIMAL:
    return "OPTIMAL";
  case rooms::RoomAssignmentStatus::FEASIBLE:
    return "FEASIBLE";
  case rooms::RoomAssignmentStatus::UNKNOWN:
    return "UNKNOWN";
  case rooms::RoomAssignmentStatus::INFEASIBLE:
    return "INFEASIBLE";
  }
  std::unreachable();
}

auto format_repr(const char* class_name, const nb::dict& fields) -> std::string {
  std::string output = class_name;
  output += '(';
  bool first = true;
  for (const auto& [key, value] : fields) {
    if (!first) {
      output += ", ";
    }
    first = false;
    output += nb::cast<std::string>(key);
    output += '=';
    output += nb::repr(value).c_str();
  }
  output += ')';
  return output;
}

template <typename Type>
void bind_equality(nb::class_<Type>& bound) {
  bound.def(
      "__eq__",
      [](const Type& self, const Type& other) -> bool { return self == other; },
      nb::is_operator()
  );
}

auto progress_point_fields(const slots::ProgressPoint& point, bool json_safe) -> nb::dict {
  nb::dict fields;
  fields["elapsed_seconds"] =
      json_safe ? finite_or_none(point.elapsed_seconds) : nb::cast(point.elapsed_seconds);
  fields["penalty"] = json_safe ? finite_or_none(point.penalty) : nb::cast(point.penalty);
  return fields;
}

auto slot_result_fields(const slots::SlotResult& self, bool json_safe) -> nb::dict {
  nb::dict fields;
  fields["found"] = self.found();
  fields["schedule"] = nb::cast(self.schedule);
  fields["penalty"] = json_safe ? finite_or_none(self.penalty) : nb::cast(self.penalty);
  fields["proximity_penalty"] =
      json_safe ? finite_or_none(self.proximity_penalty) : nb::cast(self.proximity_penalty);
  fields["high_load_penalty"] =
      json_safe ? finite_or_none(self.high_load_penalty) : nb::cast(self.high_load_penalty);
  fields["elapsed_seconds"] =
      json_safe ? finite_or_none(self.elapsed_seconds) : nb::cast(self.elapsed_seconds);
  fields["iterations"] = self.iterations;
  fields["stopped_early"] = self.stopped_early;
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

auto room_assignment_fields(const rooms::RoomAssignment& self, bool json_safe) -> nb::dict {
  nb::dict fields;
  fields["found"] = self.found();
  fields["status"] = json_safe ? nb::cast(status_name(self.status)) : nb::cast(self.status);
  fields["room_count"] = self.room_count();
  fields["extra_locations"] = self.extra_locations;
  fields["unused_capacity"] = self.unused_capacity;
  fields["elapsed_seconds"] =
      json_safe ? finite_or_none(self.elapsed_seconds) : nb::cast(self.elapsed_seconds);
  fields["non_empty_slot_count"] = self.non_empty_slot_count;
  fields["optimal_slot_count"] = self.optimal_slot_count;
  fields["feasible_slot_count"] = self.feasible_slot_count;
  fields["max_slot_elapsed_seconds"] = json_safe ? finite_or_none(self.max_slot_elapsed_seconds)
                                                 : nb::cast(self.max_slot_elapsed_seconds);
  fields["total_objective_gap"] =
      json_safe ? finite_or_none(self.total_objective_gap) : nb::cast(self.total_objective_gap);
  fields["max_slot_relative_gap"] =
      json_safe ? finite_or_none(self.max_slot_relative_gap) : nb::cast(self.max_slot_relative_gap);
  if (json_safe) {
    nb::list rooms_by_section;
    for (cetp::SectionId section_index = 0; section_index < self.rooms_by_section.num_rows();
         ++section_index) {
      rooms_by_section.append(nb::cast(self.rooms_by_section[section_index]));
    }
    fields["rooms_by_section"] = std::move(rooms_by_section);
  }
  return fields;
}

auto room_assignment_diagnostics_fields(
    const rooms::RoomAssignmentDiagnostics& self,
    bool /*json_safe*/
) -> nb::dict {
  nb::dict fields;
  fields["room_count"] = self.room_count;
  fields["extra_locations"] = self.extra_locations;
  fields["unused_capacity"] = self.unused_capacity;
  fields["shared_room_conflicts"] = self.shared_room_conflicts;
  fields["unassigned_sections"] = self.unassigned_sections;
  fields["duplicate_room_assignments"] = self.duplicate_room_assignments;
  fields["infeasible_room_assignments"] = self.infeasible_room_assignments;
  fields["multi_campus_sections"] = self.multi_campus_sections;
  fields["capacity_violations"] = self.capacity_violations;
  fields["room_count_violations"] = self.room_count_violations;
  fields["stage_2_feasible"] = self.stage_2_feasible();
  return fields;
}

auto schedule_diagnostics_fields(const evaluation::ScheduleDiagnostics& self, bool json_safe)
    -> nb::dict {
  nb::dict fields;
  fields["proximity_penalty"] =
      json_safe ? finite_or_none(self.proximity_penalty) : nb::cast(self.proximity_penalty);
  fields["high_load_penalty"] =
      json_safe ? finite_or_none(self.high_load_penalty) : nb::cast(self.high_load_penalty);
  fields["total_penalty"] =
      json_safe ? finite_or_none(self.total_penalty()) : nb::cast(self.total_penalty());
  fields["student_conflicts"] = self.student_conflicts;
  fields["student_conflict_pairs"] = self.student_conflict_pairs;
  fields["pool_violations"] = self.pool_violations;
  fields["infeasible_slot_assignments"] = self.infeasible_slot_assignments;
  fields["stage_1_feasible"] = self.stage_1_feasible();
  return fields;
}

template <typename Result, typename FieldsFunction>
void bind_result_serialization(
    nb::class_<Result>& bound,
    const char* name,
    FieldsFunction fields_function
) {
  bind_equality(bound);
  bound.def("__repr__", [name, fields_function](const Result& self) -> std::string {
    return format_repr(name, fields_function(self, false));
  });
  bound.def("to_dict", [fields_function](const Result& self) -> nb::dict {
    return fields_function(self, true);
  });
}

auto make_progress_callback(const nb::object& python_callback) -> slots::SlotProgressCallback {
  if (python_callback.is_none()) {
    return {};
  }
  if (!nb::isinstance<nb::callable>(python_callback)) {
    throw nb::type_error("callback must be callable or None");
  }
  return [python_callback](int64_t iteration, double elapsed_seconds, double best_penalty) -> bool {
    const nb::gil_scoped_acquire acquire;
    const nb::object result = python_callback(iteration, elapsed_seconds, best_penalty);
    return result.is_none() || nb::cast<bool>(result);
  };
}

template <typename Params>
void bind_stopping_validator(nb::module_& module) {
  module.def(
      "validate_stopping_condition",
      [](const Params& params, const slots::SearchBudget& budget, bool has_callback) -> void {
        params.validate_stopping(budget, has_callback);
      },
      "params"_a,
      "budget"_a = slots::SearchBudget(),
      "has_callback"_a = false
  );
}

template <typename Params, typename SolveFunction>
void bind_slot_constructor(
    nb::module_& module,
    SolveFunction solve_function,
    const char* params_argument_name,
    bool has_default
) {
  auto wrapped = [solve_function](
                     const cetp::ProblemData& problem,
                     Params params,
                     evaluation::Params evaluation_params,
                     slots::SearchBudget budget,
                     uint64_t base_seed,
                     const nb::object& python_callback
                 ) -> slots::SlotResult {
    // Construct callback while GIL is held so `release` re-acquires GIL before destruction.
    slots::SlotProgressCallback callback = make_progress_callback(python_callback);
    nb::gil_scoped_release release;
    return solve_function(problem, params, evaluation_params, budget, base_seed, callback);
  };
  if (has_default) {
    module.def(
        "construct_slots",
        wrapped,
        "problem"_a,
        nb::arg(params_argument_name) = Params{},
        "evaluation_params"_a = evaluation::Params{},
        nb::kw_only(),
        "budget"_a = slots::SearchBudget(),
        "base_seed"_a = DEFAULT_BASE_SEED,
        "callback"_a = nb::none()
    );
  } else {
    module.def(
        "construct_slots",
        wrapped,
        "problem"_a,
        nb::arg(params_argument_name),
        "evaluation_params"_a = evaluation::Params{},
        nb::kw_only(),
        "budget"_a = slots::SearchBudget(),
        "base_seed"_a = DEFAULT_BASE_SEED,
        "callback"_a = nb::none()
    );
  }
  bind_stopping_validator<Params>(module);
}

template <typename Params, typename ImproveFunction>
void bind_slot_improver(
    nb::module_& module,
    ImproveFunction improve_function,
    const char* params_argument_name,
    bool has_default
) {
  auto wrapped = [improve_function](
                     const cetp::ProblemData& problem,
                     const cetp::Schedule& schedule,
                     Params params,
                     evaluation::Params evaluation_params,
                     slots::SearchBudget budget,
                     uint64_t base_seed,
                     const nb::object& python_callback
                 ) -> slots::SlotResult {
    slots::SlotProgressCallback callback = make_progress_callback(python_callback);
    nb::gil_scoped_release release;
    return improve_function(
        problem, schedule, params, evaluation_params, budget, base_seed, callback
    );
  };
  if (has_default) {
    module.def(
        "improve_slots",
        wrapped,
        "problem"_a,
        "schedule"_a,
        nb::arg(params_argument_name) = Params{},
        "evaluation_params"_a = evaluation::Params{},
        nb::kw_only(),
        "budget"_a = slots::SearchBudget(),
        "base_seed"_a = DEFAULT_BASE_SEED,
        "callback"_a = nb::none()
    );
  } else {
    module.def(
        "improve_slots",
        wrapped,
        "problem"_a,
        "schedule"_a,
        nb::arg(params_argument_name),
        "evaluation_params"_a = evaluation::Params{},
        nb::kw_only(),
        "budget"_a = slots::SearchBudget(),
        "base_seed"_a = DEFAULT_BASE_SEED,
        "callback"_a = nb::none()
    );
  }
  bind_stopping_validator<Params>(module);
}

template <typename Params, typename ToDict>
auto bind_params_class(nb::module_& module, const char* name, ToDict to_dict)
    -> nb::class_<Params> {
  auto bound = nb::class_<Params>(module, name);
  bound.def("__copy__", [](const Params& self) -> Params { return self; });
  bound.def("__deepcopy__", [](const Params& self, const nb::object&) -> Params { return self; });
  bind_equality(bound);
  bound.def("to_dict", to_dict);
  bound.def("__repr__", [name, to_dict](const Params& self) -> std::string {
    return format_repr(name, to_dict(self));
  });
  return bound;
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
  bound.def_prop_rw("weight_1_move", &Params::weight_1_move, &Params::set_weight_1_move);
  bound.def_prop_rw("weight_2_swap", &Params::weight_2_swap, &Params::set_weight_2_swap);
  bound.def_prop_rw("weight_kempe", &Params::weight_kempe, &Params::set_weight_kempe);
  bound.def(
      "set_move_weights",
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      [](Params& self, double weight_1_move, double weight_2_swap, double weight_kempe) -> void {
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

void bind_models(nb::module_& module) {
  auto exam_section = nb::class_<cetp::ExamSection>(module, "ExamSection");
  exam_section.def(
      nb::init<std::string, Vector<std::string>, Vector<std::string>, bool>(),
      "code"_a,
      "students"_a,
      "feasible_rooms"_a,
      "single_room"_a = false
  );
  exam_section.def_prop_ro("code", &cetp::ExamSection::code);
  exam_section.def_prop_ro("students", &cetp::ExamSection::students);
  exam_section.def_prop_ro("feasible_rooms", &cetp::ExamSection::feasible_rooms);
  exam_section.def_prop_ro("single_room", &cetp::ExamSection::single_room);

  auto exam = nb::class_<cetp::Exam>(module, "Exam");
  exam.def(
      nb::init<std::string, int, Vector<cetp::ExamSection>, Vector<cetp::Timestamp>>(),
      "code"_a,
      "credits"_a,
      "sections"_a,
      "feasible_timestamps"_a
  );
  exam.def_prop_ro("code", &cetp::Exam::code);
  exam.def_prop_ro("credits", &cetp::Exam::credits);
  exam.def_prop_ro("student_count", &cetp::Exam::student_count);
  exam.def_prop_ro("sections", &cetp::Exam::sections);
  exam.def_prop_ro("feasible_timestamps", &cetp::Exam::feasible_timestamps);

  auto room = nb::class_<cetp::Room>(module, "Room");
  room.def(
      nb::init<std::string, int, std::string>(), "code"_a, "capacity"_a, "location"_a = "default"
  );
  room.def_prop_ro("code", &cetp::Room::code);
  room.def_prop_ro("capacity", &cetp::Room::capacity);
  room.def_prop_ro("location", &cetp::Room::location);

  auto problem = nb::class_<cetp::ProblemData>(module, "ProblemData");
  problem.def(
      nb::init<const Vector<cetp::Exam>&, const Vector<cetp::Room>&>(), "exams"_a, "rooms"_a
  );
  problem.def_ro("num_exams", &cetp::ProblemData::num_exams);
  problem.def_ro("num_slots", &cetp::ProblemData::num_slots);
  problem.def_ro("num_rooms", &cetp::ProblemData::num_rooms);
  problem.def_ro("num_locations", &cetp::ProblemData::num_locations);
  problem.def_ro("num_room_pools", &cetp::ProblemData::num_room_pools);
  problem.def_ro("num_sections", &cetp::ProblemData::num_sections);
  problem.def_ro("num_students", &cetp::ProblemData::num_students);
  problem.def_ro("num_enrollments", &cetp::ProblemData::num_enrollments);
  problem.def_ro("total_room_capacity", &cetp::ProblemData::total_room_capacity);
  problem.def_ro("exam_codes", &cetp::ProblemData::exam_codes);
  problem.def_ro("section_codes", &cetp::ProblemData::section_codes);
  problem.def_ro("room_codes", &cetp::ProblemData::room_codes);
  problem.def_ro("location_names", &cetp::ProblemData::location_names);
  problem.def_ro("student_codes", &cetp::ProblemData::student_codes);
  problem.def_ro("slot_timestamps", &cetp::ProblemData::slot_timestamps);
  problem.def_ro("section_to_exam", &cetp::ProblemData::section_to_exam);
}

void bind_evaluation_params(nb::module_& module) {
  using Params = evaluation::Params;
  const Params defaults;
  auto bound =
      bind_params_class<Params>(module, "EvaluationParams", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["penalty_decay_base"] = self.penalty_decay_base();
        result["max_penalty_days"] = self.max_penalty_days();
        result["high_load_penalty_weight"] = self.high_load_penalty_weight();
        result["high_load_threshold"] = self.high_load_threshold();
        return result;
      });
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](double penalty_decay_base,
             std::optional<double> max_penalty_days,
             double high_load_penalty_weight,
             double high_load_threshold) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_penalty_decay_base(penalty_decay_base);
            params.set_max_penalty_days(max_penalty_days);
            params.set_high_load_penalty_weight(high_load_penalty_weight);
            params.set_high_load_threshold(high_load_threshold);
            return params;
          }
      ),
      "penalty_decay_base"_a = defaults.penalty_decay_base(),
      "max_penalty_days"_a = defaults.max_penalty_days(),
      "high_load_penalty_weight"_a = defaults.high_load_penalty_weight(),
      "high_load_threshold"_a = defaults.high_load_threshold()
  );
  bound.def_prop_rw(
      "penalty_decay_base", &Params::penalty_decay_base, &Params::set_penalty_decay_base
  );
  bound.def_prop_rw("max_penalty_days", &Params::max_penalty_days, &Params::set_max_penalty_days);
  bound.def_prop_rw(
      "high_load_penalty_weight",
      &Params::high_load_penalty_weight,
      &Params::set_high_load_penalty_weight
  );
  bound.def_prop_rw(
      "high_load_threshold", &Params::high_load_threshold, &Params::set_high_load_threshold
  );
}

void bind_search_budget(nb::module_& module) {
  using Budget = slots::SearchBudget;
  const Budget defaults;
  auto bound =
      bind_params_class<Budget>(module, "SearchBudget", [](const Budget& self) -> nb::dict {
        nb::dict result;
        result["time_limit"] = self.time_limit();
        return result;
      });
  bound.def(nb::init<std::optional<double>>(), "time_limit"_a = defaults.time_limit());
  bound.def_prop_rw("time_limit", &Budget::time_limit, &Budget::set_time_limit);
}

void bind_construction_params(nb::module_& module) {
  using Params = slots::ConstructionParams;
  const Params defaults;
  auto bound =
      bind_params_class<Params>(module, "DsaturConstruction", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["candidate_list_size"] = self.candidate_list_size();
        result["max_retries"] = self.max_retries();
        return result;
      });
  bound.def(
      nb::new_([](int candidate_list_size, std::optional<int> max_retries) -> Params {
        Params params;
        params.set_candidate_list_size(candidate_list_size);
        params.set_max_retries(max_retries);
        return params;
      }),
      "candidate_list_size"_a = defaults.candidate_list_size(),
      "max_retries"_a = defaults.max_retries()
  );
  bound.def_prop_rw(
      "candidate_list_size", &Params::candidate_list_size, &Params::set_candidate_list_size
  );
  bound.def_prop_rw("max_retries", &Params::max_retries, &Params::set_max_retries);
}

void bind_aco_params(nb::module_& module) {
  using Params = aco::Params;
  const Params defaults;
  auto bound = bind_params_class<Params>(
      module, "AntColonyOptimization", [](const Params& self) -> nb::dict {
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
        return result;
      }
  );
  bound.def(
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
             double heuristic_smoothing) -> Params {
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
      "heuristic_smoothing"_a = defaults.heuristic_smoothing()
  );
  bound.def_prop_rw("num_iterations", &Params::num_iterations, &Params::set_num_iterations);
  bound.def_prop_rw("num_ants", &Params::num_ants, &Params::set_num_ants);
  bound.def_prop_rw("alpha", &Params::alpha, &Params::set_alpha);
  bound.def_prop_rw("beta", &Params::beta, &Params::set_beta);
  bound.def_prop_rw(
      "heuristic_smoothing", &Params::heuristic_smoothing, &Params::set_heuristic_smoothing
  );
  bound.def_prop_rw("rho", &Params::rho, &Params::set_rho);
  bound.def_prop_rw("tau_min", &Params::tau_min, &Params::set_tau_min);
  bound.def_prop_rw("tau_max", &Params::tau_max, &Params::set_tau_max);
  bound.def_prop_rw("max_retries", &Params::max_retries, &Params::set_max_retries);
  bound.def_prop_rw("num_workers", &Params::num_workers, &Params::set_num_workers);
  bound.def("set_tau_bounds", &Params::set_tau_bounds, "tau_min"_a, "tau_max"_a);
}

void bind_local_search_params(nb::module_& module) {
  using Params = local_search::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(
      module, "LocalSearch", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["max_improvements"] = self.max_improvements();
        result["patience"] = self.patience();
        return result;
      }
  );
  bound.def(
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
  );
  bound.def_prop_rw("max_improvements", &Params::max_improvements, &Params::set_max_improvements);
  bound.def_prop_rw("patience", &Params::patience, &Params::set_patience);
}

void bind_tabu_params(nb::module_& module) {
  using Params = tabu_search::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(
      module, "TabuSearch", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["num_iterations"] = self.num_iterations();
        result["min_tenure"] = self.min_tenure();
        result["max_tenure"] = self.max_tenure();
        result["candidate_list_size"] = self.candidate_list_size();
        return result;
      }
  );
  bound.def(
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
  );
  bound.def_prop_rw("num_iterations", &Params::num_iterations, &Params::set_num_iterations);
  bound.def_prop_rw("min_tenure", &Params::min_tenure, &Params::set_min_tenure);
  bound.def_prop_rw("max_tenure", &Params::max_tenure, &Params::set_max_tenure);
  bound.def_prop_rw(
      "candidate_list_size", &Params::candidate_list_size, &Params::set_candidate_list_size
  );
  bound.def("set_tenure_bounds", &Params::set_tenure_bounds, "min_tenure"_a, "max_tenure"_a);
}

void bind_simulated_annealing_params(nb::module_& module) {
  using Params = simulated_annealing::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(
      module, "SimulatedAnnealing", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["num_iterations"] = self.num_iterations();
        result["initial_temp"] = self.initial_temp();
        result["cooling_rate"] = self.cooling_rate();
        result["min_temp"] = self.min_temp();
        return result;
      }
  );
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](std::optional<int> num_iterations,
             double initial_temp,
             std::optional<double> cooling_rate,
             double min_temp,
             double weight_1_move,
             double weight_2_swap,
             double weight_kempe) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_num_iterations(num_iterations);
            params.set_temp_bounds(min_temp, initial_temp);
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
      "initial_temp"_a = defaults.initial_temp(),
      "cooling_rate"_a = defaults.cooling_rate(),
      "min_temp"_a = defaults.min_temp(),
      "weight_1_move"_a = defaults.weight_1_move(),
      "weight_2_swap"_a = defaults.weight_2_swap(),
      "weight_kempe"_a = defaults.weight_kempe()
  );
  bound.def_prop_rw("num_iterations", &Params::num_iterations, &Params::set_num_iterations);
  bound.def_prop_rw("initial_temp", &Params::initial_temp, &Params::set_initial_temp);
  bound.def_prop_rw("cooling_rate", &Params::cooling_rate, &Params::set_cooling_rate);
  bound.def_prop_rw("min_temp", &Params::min_temp, &Params::set_min_temp);
  bound.def("set_temp_bounds", &Params::set_temp_bounds, "min_temp"_a, "initial_temp"_a);
}

void bind_late_acceptance_params(nb::module_& module) {
  using Params = late_acceptance::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(
      module, "LateAcceptance", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["num_iterations"] = self.num_iterations();
        result["history_length"] = self.history_length();
        return result;
      }
  );
  bound.def(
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
  );
  bound.def_prop_rw("num_iterations", &Params::num_iterations, &Params::set_num_iterations);
  bound.def_prop_rw("history_length", &Params::history_length, &Params::set_history_length);
}

void bind_great_deluge_params(nb::module_& module) {
  using Params = great_deluge::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(
      module, "GreatDeluge", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["num_iterations"] = self.num_iterations();
        result["initial_level_factor"] = self.initial_level_factor();
        return result;
      }
  );
  bound.def(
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
  );
  bound.def_prop_rw("num_iterations", &Params::num_iterations, &Params::set_num_iterations);
  bound.def_prop_rw(
      "initial_level_factor", &Params::initial_level_factor, &Params::set_initial_level_factor
  );
}

void bind_room_params(nb::module_& module) {
  using Params = rooms::Params;
  const Params defaults;
  auto bound =
      bind_params_class<Params>(module, "RoomAssignmentParams", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["slot_time_limit"] = self.slot_time_limit();
        result["num_workers"] = self.num_workers();
        return result;
      });
  bound.def(
      nb::new_([](double slot_time_limit, int num_workers) -> Params {
        Params params;
        params.set_slot_time_limit(slot_time_limit);
        params.set_num_workers(num_workers);
        return params;
      }),
      "slot_time_limit"_a = defaults.slot_time_limit(),
      "num_workers"_a = defaults.num_workers()
  );
  bound.def_prop_rw("slot_time_limit", &Params::slot_time_limit, &Params::set_slot_time_limit);
  bound.def_prop_rw("num_workers", &Params::num_workers, &Params::set_num_workers);
}

void bind_params(nb::module_& module) {
  bind_evaluation_params(module);
  bind_search_budget(module);
  bind_construction_params(module);
  bind_aco_params(module);
  bind_local_search_params(module);
  bind_tabu_params(module);
  bind_simulated_annealing_params(module);
  bind_late_acceptance_params(module);
  bind_great_deluge_params(module);
  bind_room_params(module);
}

void bind_results(nb::module_& module) {
  auto progress_point = nb::class_<slots::ProgressPoint>(module, "ProgressPoint");
  progress_point.def(nb::init<double, double>(), "elapsed_seconds"_a = 0.0, "penalty"_a = INFINITY);
  progress_point.def_ro("elapsed_seconds", &slots::ProgressPoint::elapsed_seconds);
  progress_point.def_ro("penalty", &slots::ProgressPoint::penalty);
  bind_result_serialization(progress_point, "ProgressPoint", &progress_point_fields);

  auto slot_result = nb::class_<slots::SlotResult>(module, "SlotResult");
  slot_result.def(
      nb::new_(
          [](cetp::Schedule schedule,
             double penalty,
             double elapsed_seconds,
             int64_t iterations,
             bool stopped_early,
             Vector<slots::ProgressPoint> history,
             std::optional<double> proximity_penalty,
             std::optional<double> high_load_penalty) -> slots::SlotResult {
            double resolved_proximity = INFINITY;
            double resolved_high_load = INFINITY;
            if (proximity_penalty.has_value() && high_load_penalty.has_value()) {
              resolved_proximity = *proximity_penalty;
              resolved_high_load = *high_load_penalty;
            } else if (proximity_penalty.has_value()) {
              resolved_proximity = *proximity_penalty;
              resolved_high_load = std::isinf(penalty) ? INFINITY : (penalty - *proximity_penalty);
            } else if (high_load_penalty.has_value()) {
              resolved_high_load = *high_load_penalty;
              resolved_proximity = std::isinf(penalty) ? INFINITY : (penalty - *high_load_penalty);
            } else if (!std::isinf(penalty)) {
              resolved_proximity = penalty;
              resolved_high_load = 0.0;
            }
            return {
                .schedule = std::move(schedule),
                .penalty = penalty,
                .proximity_penalty = resolved_proximity,
                .high_load_penalty = resolved_high_load,
                .elapsed_seconds = elapsed_seconds,
                .iterations = iterations,
                .stopped_early = stopped_early,
                .history = std::move(history),
            };
          }
      ),
      "schedule"_a = cetp::Schedule{},
      "penalty"_a = INFINITY,
      "elapsed_seconds"_a = 0.0,
      "iterations"_a = int64_t{0},
      "stopped_early"_a = false,
      "history"_a = Vector<slots::ProgressPoint>{},
      "proximity_penalty"_a = std::nullopt,
      "high_load_penalty"_a = std::nullopt
  );
  slot_result.def_prop_ro("found", &slots::SlotResult::found);
  slot_result.def_ro("schedule", &slots::SlotResult::schedule);
  slot_result.def_ro("penalty", &slots::SlotResult::penalty);
  slot_result.def_ro("proximity_penalty", &slots::SlotResult::proximity_penalty);
  slot_result.def_ro("high_load_penalty", &slots::SlotResult::high_load_penalty);
  slot_result.def_ro("elapsed_seconds", &slots::SlotResult::elapsed_seconds);
  slot_result.def_ro("iterations", &slots::SlotResult::iterations);
  slot_result.def_ro("stopped_early", &slots::SlotResult::stopped_early);
  slot_result.def_ro("history", &slots::SlotResult::history);
  bind_result_serialization(slot_result, "SlotResult", &slot_result_fields);

  auto status = nb::enum_<rooms::RoomAssignmentStatus>(module, "RoomAssignmentStatus");
  status.value("OPTIMAL", rooms::RoomAssignmentStatus::OPTIMAL);
  status.value("FEASIBLE", rooms::RoomAssignmentStatus::FEASIBLE);
  status.value("UNKNOWN", rooms::RoomAssignmentStatus::UNKNOWN);
  status.value("INFEASIBLE", rooms::RoomAssignmentStatus::INFEASIBLE);

  auto room_assignment = nb::class_<rooms::RoomAssignment>(module, "RoomAssignment");
  room_assignment.def_prop_ro("found", &rooms::RoomAssignment::found);
  room_assignment.def_ro("status", &rooms::RoomAssignment::status);
  room_assignment.def_prop_ro("room_count", &rooms::RoomAssignment::room_count);
  room_assignment.def_ro("extra_locations", &rooms::RoomAssignment::extra_locations);
  room_assignment.def_ro("unused_capacity", &rooms::RoomAssignment::unused_capacity);
  room_assignment.def_ro("elapsed_seconds", &rooms::RoomAssignment::elapsed_seconds);
  room_assignment.def_ro("non_empty_slot_count", &rooms::RoomAssignment::non_empty_slot_count);
  room_assignment.def_ro("optimal_slot_count", &rooms::RoomAssignment::optimal_slot_count);
  room_assignment.def_ro("feasible_slot_count", &rooms::RoomAssignment::feasible_slot_count);
  room_assignment.def_ro(
      "max_slot_elapsed_seconds", &rooms::RoomAssignment::max_slot_elapsed_seconds
  );
  room_assignment.def_ro("total_objective_gap", &rooms::RoomAssignment::total_objective_gap);
  room_assignment.def_ro("max_slot_relative_gap", &rooms::RoomAssignment::max_slot_relative_gap);
  room_assignment.def(
      "rooms_for_section", &rooms::RoomAssignment::rooms_for_section, "section_id"_a
  );
  bind_result_serialization(room_assignment, "RoomAssignment", &room_assignment_fields);

  auto room_diagnostics =
      nb::class_<rooms::RoomAssignmentDiagnostics>(module, "RoomAssignmentDiagnostics");
  room_diagnostics.def_ro("room_count", &rooms::RoomAssignmentDiagnostics::room_count);
  room_diagnostics.def_ro("extra_locations", &rooms::RoomAssignmentDiagnostics::extra_locations);
  room_diagnostics.def_ro("unused_capacity", &rooms::RoomAssignmentDiagnostics::unused_capacity);
  room_diagnostics.def_ro(
      "shared_room_conflicts", &rooms::RoomAssignmentDiagnostics::shared_room_conflicts
  );
  room_diagnostics.def_ro(
      "unassigned_sections", &rooms::RoomAssignmentDiagnostics::unassigned_sections
  );
  room_diagnostics.def_ro(
      "duplicate_room_assignments", &rooms::RoomAssignmentDiagnostics::duplicate_room_assignments
  );
  room_diagnostics.def_ro(
      "infeasible_room_assignments", &rooms::RoomAssignmentDiagnostics::infeasible_room_assignments
  );
  room_diagnostics.def_ro(
      "multi_campus_sections", &rooms::RoomAssignmentDiagnostics::multi_campus_sections
  );
  room_diagnostics.def_ro(
      "capacity_violations", &rooms::RoomAssignmentDiagnostics::capacity_violations
  );
  room_diagnostics.def_ro(
      "room_count_violations", &rooms::RoomAssignmentDiagnostics::room_count_violations
  );
  room_diagnostics.def_prop_ro(
      "stage_2_feasible", &rooms::RoomAssignmentDiagnostics::stage_2_feasible
  );
  bind_result_serialization(
      room_diagnostics, "RoomAssignmentDiagnostics", &room_assignment_diagnostics_fields
  );

  auto schedule_diagnostics =
      nb::class_<evaluation::ScheduleDiagnostics>(module, "ScheduleDiagnostics");
  schedule_diagnostics.def_ro(
      "proximity_penalty", &evaluation::ScheduleDiagnostics::proximity_penalty
  );
  schedule_diagnostics.def_ro(
      "high_load_penalty", &evaluation::ScheduleDiagnostics::high_load_penalty
  );
  schedule_diagnostics.def_prop_ro(
      "total_penalty", &evaluation::ScheduleDiagnostics::total_penalty
  );
  schedule_diagnostics.def_ro(
      "student_conflicts", &evaluation::ScheduleDiagnostics::student_conflicts
  );
  schedule_diagnostics.def_ro(
      "student_conflict_pairs", &evaluation::ScheduleDiagnostics::student_conflict_pairs
  );
  schedule_diagnostics.def_ro("pool_violations", &evaluation::ScheduleDiagnostics::pool_violations);
  schedule_diagnostics.def_ro(
      "infeasible_slot_assignments", &evaluation::ScheduleDiagnostics::infeasible_slot_assignments
  );
  schedule_diagnostics.def_prop_ro(
      "stage_1_feasible", &evaluation::ScheduleDiagnostics::stage_1_feasible
  );
  bind_result_serialization(
      schedule_diagnostics, "ScheduleDiagnostics", &schedule_diagnostics_fields
  );
}

auto solve_pure_aco(
    const cetp::ProblemData& problem,
    aco::Params params,
    evaluation::Params evaluation_params,
    slots::SearchBudget budget,
    uint64_t base_seed,
    const slots::SlotProgressCallback& callback
) -> slots::SlotResult {
  return aco::solve(problem, params, evaluation_params, budget, base_seed, callback);
}

auto solve_memetic_aco(
    const cetp::ProblemData& problem,
    aco::Params ant_colony_params,
    local_search::Params local_search_params,
    evaluation::Params evaluation_params,
    slots::SearchBudget budget,
    uint64_t base_seed,
    const slots::SlotProgressCallback& callback
) -> slots::SlotResult {
  local_search_params.validate_stopping(budget, false);
  const aco::IterationBestIntensifier intensifier =
      [&problem, local_search_params, evaluation_params](
          slots::SlotState& state, const aco::IterationBestContext& context
      ) -> bool {
    const slots::SlotResult improved = local_search::improve(
        problem,
        state.assigned_slots(),
        local_search_params,
        evaluation_params,
        context.remaining_budget,
        context.seed
    );
    if (improved.found() && improved.penalty < state.penalty()) {
      state.load(improved.schedule);
    }
    return improved.stopped_early;
  };
  return aco::solve(
      problem, ant_colony_params, evaluation_params, budget, base_seed, callback, intensifier
  );
}

void bind_solvers(nb::module_& module) {
  bind_slot_constructor<slots::ConstructionParams>(
      module, &slots::construct_slots, "construction_params", true
  );
  bind_slot_constructor<aco::Params>(module, &solve_pure_aco, "ant_colony_params", false);

  module.def(
      "construct_slots_memetic_aco",
      [](const cetp::ProblemData& problem,
         aco::Params ant_colony_params,
         local_search::Params local_search_params,
         evaluation::Params evaluation_params,
         slots::SearchBudget budget,
         uint64_t base_seed,
         const nb::object& python_callback) -> slots::SlotResult {
        slots::SlotProgressCallback callback = make_progress_callback(python_callback);
        nb::gil_scoped_release release;
        return solve_memetic_aco(
            problem,
            ant_colony_params,
            local_search_params,
            evaluation_params,
            budget,
            base_seed,
            callback
        );
      },
      "problem"_a,
      "ant_colony_params"_a = aco::Params{},
      "local_search_params"_a = local_search::Params{},
      "evaluation_params"_a = evaluation::Params{},
      nb::kw_only(),
      "budget"_a = slots::SearchBudget(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      "callback"_a = nb::none()
  );

  bind_slot_improver<local_search::Params>(
      module, &local_search::improve, "local_search_params", true
  );
  bind_slot_improver<tabu_search::Params>(
      module, &tabu_search::improve, "tabu_search_params", false
  );
  bind_slot_improver<simulated_annealing::Params>(
      module, &simulated_annealing::improve, "simulated_annealing_params", false
  );
  bind_slot_improver<late_acceptance::Params>(
      module, &late_acceptance::improve, "late_acceptance_params", false
  );
  bind_slot_improver<great_deluge::Params>(
      module, &great_deluge::improve, "great_deluge_params", false
  );

  module.def(
      "assign_rooms",
      &rooms::assign_rooms,
      "problem"_a,
      "schedule"_a,
      "room_params"_a = rooms::Params{},
      nb::kw_only(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "diagnose_room_assignment",
      [](const cetp::ProblemData& problem,
         const cetp::Schedule& schedule,
         const Vector<Vector<cetp::RoomId>>& rooms_by_section) -> rooms::RoomAssignmentDiagnostics {
        JaggedArray<cetp::RoomId> flattened;
        flattened.reserve_num_rows(rooms_by_section.size());
        for (const Vector<cetp::RoomId>& row : rooms_by_section) {
          flattened.append_row(row);
        }
        return rooms::diagnose_room_assignment(problem, schedule, flattened);
      },
      "problem"_a,
      "schedule"_a,
      "rooms_by_section"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "diagnose_room_assignment",
      [](const cetp::ProblemData& problem,
         const cetp::Schedule& schedule,
         const rooms::RoomAssignment& room_assignment) -> rooms::RoomAssignmentDiagnostics {
        if (!room_assignment.found()) {
          throw invalid_argument("Cannot diagnose rooms from an unfound RoomAssignment");
        }
        return rooms::diagnose_room_assignment(problem, schedule, room_assignment.rooms_by_section);
      },
      "problem"_a,
      "schedule"_a,
      "room_assignment"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "validate_schedule",
      &cetp::validate_schedule,
      "problem"_a,
      "schedule"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "diagnose_schedule",
      &evaluation::diagnose_schedule,
      "problem"_a,
      "schedule"_a,
      "evaluation_params"_a = evaluation::Params{},
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "evaluate_schedule",
      &evaluation::evaluate_schedule,
      "problem"_a,
      "schedule"_a,
      "evaluation_params"_a = evaluation::Params{},
      nb::call_guard<nb::gil_scoped_release>()
  );
}

}  // namespace

NB_MODULE(cetp_solvers, module) {
  module.doc() =
      "Some metaheuristic approaches for the Capacitated Examination Timetabling Problem (CETP).";
  bind_models(module);
  bind_params(module);
  bind_results(module);
  bind_solvers(module);
}
