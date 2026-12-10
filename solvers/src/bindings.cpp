// clang-format off
// NOLINTBEGIN(modernize-use-designated-initializers)

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <type_traits>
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
#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "rooms/params.hpp"
#include "rooms/room_allocator.hpp"
#include "rooms/room_assignment.hpp"
#include "slots/constructive/aco/ant_colony.hpp"
#include "slots/constructive/aco/params.hpp"
#include "slots/constructive/dsatur/dsatur.hpp"
#include "slots/constructive/dsatur/params.hpp"
#include "slots/core/search_budget.hpp"
#include "slots/core/slot_result.hpp"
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

template <typename Type>
void bind_equality(nb::class_<Type>& bound) {
  bound.def("__eq__", [](const Type& self, const Type& other) -> bool { return self == other; }, nb::is_operator());
}

auto finite_or_none(double value) -> nb::object { return std::isfinite(value) ? nb::cast(value) : nb::none(); }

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
  return "UNKNOWN";
}

void append_repr_field(std::string& output, bool& first, const char* name, const nb::handle& value) {
  if (!first) {
    output += ", ";
  }
  first = false;
  output += name;
  output += '=';
  output += nb::repr(value).c_str();
}

auto progress_point_to_dict(const slots::ProgressPoint& point) -> nb::dict {
  nb::dict result;
  result["elapsed_seconds"] = finite_or_none(point.elapsed_seconds);
  result["penalty"] = finite_or_none(point.penalty);
  return result;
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

template <typename Params, typename SolveFunction>
void bind_slot_constructor(nb::module_& module, const char* name, SolveFunction solve_function, const char* params_argument_name) {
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
  module.def(
      name,
      wrapped,
      "problem"_a,
      nb::arg(params_argument_name) = Params{},
      "evaluation_params"_a = evaluation::Params{},
      nb::kw_only(),
      "budget"_a = slots::SearchBudget(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      "callback"_a = nb::none()
  );
}

template <typename Params, typename ImproveFunction>
void bind_slot_improver(nb::module_& module, const char* name, ImproveFunction improve_function, const char* params_argument_name) {
  auto wrapped = [improve_function](
                     const cetp::ProblemData& problem,
                     const Vector<int>& schedule,
                     Params params,
                     evaluation::Params evaluation_params,
                     slots::SearchBudget budget,
                     uint64_t base_seed,
                     const nb::object& python_callback
                 ) -> slots::SlotResult {
    slots::SlotProgressCallback callback = make_progress_callback(python_callback);
    nb::gil_scoped_release release;
    return improve_function(problem, schedule, params, evaluation_params, budget, base_seed, callback);
  };
  module.def(
      name,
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
}

/** Descriptor for a single read-write property on a bound configuration class. */
template <typename Getter, typename Setter>
struct Field {
  const char* name;
  Getter getter;
  Setter setter;
};

template <typename Getter, typename Setter>
Field(const char*, Getter, Setter) -> Field<Getter, Setter>;

/** Descriptor for an atomic coupled-pair setter referencing two field indices. */
template <std::size_t FirstIndex, std::size_t SecondIndex, typename PairSetter>
struct CoupledSetter {
  static constexpr std::size_t first_index = FirstIndex;
  static constexpr std::size_t second_index = SecondIndex;
  const char* method_name;
  PairSetter setter;
};

template <std::size_t FirstIndex, std::size_t SecondIndex, typename PairSetter>
constexpr auto make_coupled_setter(const char* method_name, PairSetter setter) -> CoupledSetter<FirstIndex, SecondIndex, PairSetter> {
  return {.method_name = method_name, .setter = setter};
}

template <typename Params, typename FieldType>
using FieldValue = std::remove_cvref_t<std::invoke_result_t<decltype(std::declval<FieldType>().getter), const Params&>>;

template <std::size_t Index, typename... Coupled>
constexpr auto is_coupled_index() noexcept -> bool {
  return ((Index == Coupled::first_index || Index == Coupled::second_index) || ...);
}

template <typename Params, typename... Fields, std::size_t... FieldIndices>
void bind_config_init_simple(
    nb::class_<Params>& bound,
    const std::tuple<Fields...>& fields,
    std::index_sequence<FieldIndices...> /*unused*/
) {
  const Params defaults;
  bound.def(
      nb::new_([fields](FieldValue<Params, Fields>... values) -> Params {
        Params params;
        auto values_tuple = std::forward_as_tuple(values...);
        (std::invoke(std::get<FieldIndices>(fields).setter, params, std::get<FieldIndices>(values_tuple)), ...);
        return params;
      }),
      (nb::arg(std::get<FieldIndices>(fields).name) = std::invoke(std::get<FieldIndices>(fields).getter, defaults))...
  );
}

template <typename Params, typename... Fields, typename... Coupled, std::size_t... FieldIndices, std::size_t... CoupledIndices>
void bind_config_init_coupled(
    nb::class_<Params>& bound,
    const std::tuple<Fields...>& fields,
    const std::tuple<Coupled...>& coupled,
    std::index_sequence<FieldIndices...> /*unused*/,
    std::index_sequence<CoupledIndices...> /*unused*/
) {
  const Params defaults;
  bound.def(
      nb::new_([fields, coupled](FieldValue<Params, Fields>... values) -> Params {
        Params params;
        auto values_tuple = std::forward_as_tuple(values...);
        (
            [&]() {
              if constexpr (!is_coupled_index<FieldIndices, Coupled...>()) {
                std::invoke(std::get<FieldIndices>(fields).setter, params, std::get<FieldIndices>(values_tuple));
              }
            }(),
            ...);
        (std::invoke(
             std::get<CoupledIndices>(coupled).setter,
             params,
             std::get<std::tuple_element_t<CoupledIndices, std::tuple<Coupled...>>::first_index>(values_tuple),
             std::get<std::tuple_element_t<CoupledIndices, std::tuple<Coupled...>>::second_index>(values_tuple)
         ),
         ...);
        return params;
      }),
      (nb::arg(std::get<FieldIndices>(fields).name) = std::invoke(std::get<FieldIndices>(fields).getter, defaults))...
  );
}

template <typename Params, typename... Fields, typename... Coupled>
void bind_config_class(nb::module_& module, const char* class_name, std::tuple<Fields...> fields, std::tuple<Coupled...> coupled = {}) {
  auto bound = nb::class_<Params>(module, class_name);
  if constexpr (sizeof...(Coupled) == 0) {
    bind_config_init_simple<Params>(bound, fields, std::index_sequence_for<Fields...>{});
  } else {
    bind_config_init_coupled<Params>(bound, fields, coupled, std::index_sequence_for<Fields...>{}, std::index_sequence_for<Coupled...>{});
  }
  bound.def("__copy__", [](const Params& self) -> Params { return self; });
  bound.def("__deepcopy__", [](const Params& self, const nb::object&) -> Params { return self; });
  bind_equality(bound);
  bound.def("__repr__", [class_name, fields](const Params& self) -> std::string {
    std::string output = class_name;
    output += '(';
    bool first = true;
    std::apply([&](const auto&... field) -> auto { (append_repr_field(output, first, field.name, nb::cast(std::invoke(field.getter, self))), ...); }, fields);
    output += ')';
    return output;
  });
  bound.def("to_dict", [fields](const Params& self) -> nb::dict {
    nb::dict result;
    std::apply([&](const auto&... field) -> auto { ((result[field.name] = nb::cast(std::invoke(field.getter, self))), ...); }, fields);
    return result;
  });
  std::apply([&](const auto&... field) -> auto { (bound.def_prop_rw(field.name, field.getter, field.setter), ...); }, fields);
  std::apply(
      [&](const auto&... pair) -> auto {
        (bound.def(
             pair.method_name,
             pair.setter,
             nb::arg(std::get<std::remove_cvref_t<decltype(pair)>::first_index>(fields).name),
             nb::arg(std::get<std::remove_cvref_t<decltype(pair)>::second_index>(fields).name)
         ),
         ...);
      },
      coupled
  );
}

void bind_models(nb::module_& module) {
  auto exam_section = nb::class_<cetp::ExamSection>(module, "ExamSection");
  exam_section.def(
      nb::init<std::string, Vector<std::string>, Vector<std::string>>(),
      "code"_a,
      "students"_a,
      "feasible_rooms"_a
  );
  exam_section.def_prop_ro("code", &cetp::ExamSection::code);
  exam_section.def_prop_ro("students", &cetp::ExamSection::students);
  exam_section.def_prop_ro("feasible_rooms", &cetp::ExamSection::feasible_rooms);

  auto exam = nb::class_<cetp::Exam>(module, "Exam");
  exam.def(
      nb::init<std::string, int, Vector<cetp::ExamSection>, Vector<int64_t>>(),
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
  room.def(nb::init<std::string, int, std::string>(), "code"_a, "capacity"_a, "location"_a = "default");
  room.def_prop_ro("code", &cetp::Room::code);
  room.def_prop_ro("capacity", &cetp::Room::capacity);
  room.def_prop_ro("location", &cetp::Room::location);

  auto problem = nb::class_<cetp::ProblemData>(module, "ProblemData");
  problem.def(nb::init<const Vector<cetp::Exam>&, const Vector<cetp::Room>&>(), "exams"_a, "rooms"_a);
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

void bind_params(nb::module_& module) {
  constexpr std::size_t ACO_TAU_MIN_INDEX = 5;
  constexpr std::size_t ACO_TAU_MAX_INDEX = 6;
  constexpr std::size_t TRAJECTORY_PROB_1_MOVE_INDEX = 4;
  constexpr std::size_t TRAJECTORY_PROB_KEMPE_INDEX = 5;

  bind_config_class<evaluation::Params>(
      module,
      "EvaluationParams",
      std::tuple{
          Field{"penalty_decay_base", &evaluation::Params::penalty_decay_base, &evaluation::Params::set_penalty_decay_base},
      }
  );

  bind_config_class<slots::SearchBudget>(
      module,
      "SearchBudget",
      std::tuple{
          Field{"time_limit", &slots::SearchBudget::time_limit, &slots::SearchBudget::set_time_limit},
      }
  );

  bind_config_class<slots::ConstructionParams>(
      module,
      "DsaturConstruction",
      std::tuple{
          Field{"candidate_list_size", &slots::ConstructionParams::candidate_list_size, &slots::ConstructionParams::set_candidate_list_size},
          Field{"max_retries", &slots::ConstructionParams::max_retries, &slots::ConstructionParams::set_max_retries},
      }
  );

  bind_config_class<aco::Params>(
      module,
      "AntColonyOptimization",
      std::tuple{
          Field{"num_iterations", &aco::Params::num_iterations, &aco::Params::set_num_iterations},
          Field{"num_ants", &aco::Params::num_ants, &aco::Params::set_num_ants},
          Field{"alpha", &aco::Params::alpha, &aco::Params::set_alpha},
          Field{"beta", &aco::Params::beta, &aco::Params::set_beta},
          Field{"rho", &aco::Params::rho, &aco::Params::set_rho},
          Field{"tau_min", &aco::Params::tau_min, &aco::Params::set_tau_min},
          Field{"tau_max", &aco::Params::tau_max, &aco::Params::set_tau_max},
          Field{"max_retries", &aco::Params::max_retries, &aco::Params::set_max_retries},
          Field{"num_workers", &aco::Params::num_workers, &aco::Params::set_num_workers},
      },
      std::tuple{make_coupled_setter<ACO_TAU_MIN_INDEX, ACO_TAU_MAX_INDEX>("set_tau_bounds", &aco::Params::set_tau_bounds)}
  );

  bind_config_class<local_search::Params>(
      module,
      "LocalSearch",
      std::tuple{
          Field{"prob_1_move", &local_search::Params::prob_1_move, &local_search::Params::set_prob_1_move},
          Field{"prob_kempe", &local_search::Params::prob_kempe, &local_search::Params::set_prob_kempe},
          Field{"max_improvements", &local_search::Params::max_improvements, &local_search::Params::set_max_improvements},
          Field{"patience", &local_search::Params::patience, &local_search::Params::set_patience},
      },
      std::tuple{make_coupled_setter<0, 1>("set_move_probs", &local_search::Params::set_move_probs)}
  );

  bind_config_class<tabu_search::Params>(
      module,
      "TabuSearch",
      std::tuple{
          Field{"num_iterations", &tabu_search::Params::num_iterations, &tabu_search::Params::set_num_iterations},
          Field{"min_tenure", &tabu_search::Params::min_tenure, &tabu_search::Params::set_min_tenure},
          Field{"max_tenure", &tabu_search::Params::max_tenure, &tabu_search::Params::set_max_tenure},
          Field{"candidate_list_size", &tabu_search::Params::candidate_list_size, &tabu_search::Params::set_candidate_list_size},
          Field{"prob_1_move", &tabu_search::Params::prob_1_move, &tabu_search::Params::set_prob_1_move},
          Field{"prob_kempe", &tabu_search::Params::prob_kempe, &tabu_search::Params::set_prob_kempe},
      },
      std::tuple{
          make_coupled_setter<1, 2>("set_tenure_bounds", &tabu_search::Params::set_tenure_bounds),
          make_coupled_setter<TRAJECTORY_PROB_1_MOVE_INDEX, TRAJECTORY_PROB_KEMPE_INDEX>(
            "set_move_probs", &tabu_search::Params::set_move_probs
          ),
      }
  );

  bind_config_class<simulated_annealing::Params>(
      module,
      "SimulatedAnnealing",
      std::tuple{
          Field{"num_iterations", &simulated_annealing::Params::num_iterations, &simulated_annealing::Params::set_num_iterations},
          Field{"initial_temp", &simulated_annealing::Params::initial_temp, &simulated_annealing::Params::set_initial_temp},
          Field{"cooling_rate", &simulated_annealing::Params::cooling_rate, &simulated_annealing::Params::set_cooling_rate},
          Field{"min_temp", &simulated_annealing::Params::min_temp, &simulated_annealing::Params::set_min_temp},
          Field{"prob_1_move", &simulated_annealing::Params::prob_1_move, &simulated_annealing::Params::set_prob_1_move},
          Field{"prob_kempe", &simulated_annealing::Params::prob_kempe, &simulated_annealing::Params::set_prob_kempe},
      },
      std::tuple{
          make_coupled_setter<3, 1>("set_temp_bounds", &simulated_annealing::Params::set_temp_bounds),
          make_coupled_setter<TRAJECTORY_PROB_1_MOVE_INDEX, TRAJECTORY_PROB_KEMPE_INDEX>(
              "set_move_probs", &simulated_annealing::Params::set_move_probs
          ),
      }
  );

  bind_config_class<late_acceptance::Params>(
      module,
      "LateAcceptance",
      std::tuple{
          Field{"num_iterations", &late_acceptance::Params::num_iterations, &late_acceptance::Params::set_num_iterations},
          Field{"history_length", &late_acceptance::Params::history_length, &late_acceptance::Params::set_history_length},
          Field{"prob_1_move", &late_acceptance::Params::prob_1_move, &late_acceptance::Params::set_prob_1_move},
          Field{"prob_kempe", &late_acceptance::Params::prob_kempe, &late_acceptance::Params::set_prob_kempe},
      },
      std::tuple{
          make_coupled_setter<2, 3>("set_move_probs", &late_acceptance::Params::set_move_probs),
      }
  );

  bind_config_class<great_deluge::Params>(
      module,
      "GreatDeluge",
      std::tuple{
          Field{"num_iterations", &great_deluge::Params::num_iterations, &great_deluge::Params::set_num_iterations},
          Field{"initial_level_factor", &great_deluge::Params::initial_level_factor, &great_deluge::Params::set_initial_level_factor},
          Field{"prob_1_move", &great_deluge::Params::prob_1_move, &great_deluge::Params::set_prob_1_move},
          Field{"prob_kempe", &great_deluge::Params::prob_kempe, &great_deluge::Params::set_prob_kempe},
      },
      std::tuple{
          make_coupled_setter<2, 3>("set_move_probs", &great_deluge::Params::set_move_probs),
      }
  );

  bind_config_class<rooms::Params>(
      module,
      "RoomAssignmentParams",
      std::tuple{
          Field{"slot_time_limit", &rooms::Params::slot_time_limit, &rooms::Params::set_slot_time_limit},
          Field{"num_workers", &rooms::Params::num_workers, &rooms::Params::set_num_workers},
      }
  );
}

void bind_results(nb::module_& module) {
  auto progress_point = nb::class_<slots::ProgressPoint>(module, "ProgressPoint");
  progress_point.def(nb::init<double, double>(), "elapsed_seconds"_a = 0.0, "penalty"_a = INFINITY);
  progress_point.def_ro("elapsed_seconds", &slots::ProgressPoint::elapsed_seconds);
  progress_point.def_ro("penalty", &slots::ProgressPoint::penalty);
  bind_equality(progress_point);
  progress_point.def("__repr__", [](const slots::ProgressPoint& self) -> std::string {
    std::string output = "ProgressPoint(";
    bool first = true;
    append_repr_field(output, first, "elapsed_seconds", nb::cast(self.elapsed_seconds));
    append_repr_field(output, first, "penalty", nb::cast(self.penalty));
    output += ')';
    return output;
  });
  progress_point.def("to_dict", &progress_point_to_dict);

  auto slot_result = nb::class_<slots::SlotResult>(module, "SlotResult");
  slot_result.def(
      nb::init<Vector<int>, double, double, int64_t, bool, Vector<slots::ProgressPoint>>(),
      "schedule"_a = Vector<int>{},
      "penalty"_a = INFINITY,
      "elapsed_seconds"_a = 0.0,
      "iterations"_a = int64_t{0},
      "stopped_early"_a = false,
      "history"_a = Vector<slots::ProgressPoint>{}
  );
  slot_result.def_prop_ro("found", &slots::SlotResult::found);
  slot_result.def_ro("schedule", &slots::SlotResult::schedule);
  slot_result.def_ro("penalty", &slots::SlotResult::penalty);
  slot_result.def_ro("elapsed_seconds", &slots::SlotResult::elapsed_seconds);
  slot_result.def_ro("iterations", &slots::SlotResult::iterations);
  slot_result.def_ro("stopped_early", &slots::SlotResult::stopped_early);
  slot_result.def_ro("history", &slots::SlotResult::history);
  bind_equality(slot_result);
  slot_result.def("__repr__", [](const slots::SlotResult& self) -> std::string {
    std::string output = "SlotResult(";
    bool first = true;
    append_repr_field(output, first, "found", nb::cast(self.found()));
    append_repr_field(output, first, "schedule", nb::cast(self.schedule));
    append_repr_field(output, first, "penalty", nb::cast(self.penalty));
    append_repr_field(output, first, "elapsed_seconds", nb::cast(self.elapsed_seconds));
    append_repr_field(output, first, "iterations", nb::cast(self.iterations));
    append_repr_field(output, first, "stopped_early", nb::cast(self.stopped_early));
    append_repr_field(output, first, "history", nb::cast(self.history));
    output += ')';
    return output;
  });
  slot_result.def("to_dict", [](const slots::SlotResult& self) -> nb::dict {
    nb::dict result;
    result["found"] = self.found();
    result["schedule"] = nb::cast(self.schedule);
    result["penalty"] = finite_or_none(self.penalty);
    result["elapsed_seconds"] = finite_or_none(self.elapsed_seconds);
    result["iterations"] = self.iterations;
    result["stopped_early"] = self.stopped_early;
    nb::list history;
    for (const slots::ProgressPoint& point : self.history) {
      history.append(progress_point_to_dict(point));
    }
    result["history"] = std::move(history);
    return result;
  });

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
  room_assignment.def("rooms_for_section", &rooms::RoomAssignment::rooms_for_section, "section_id"_a);
  bind_equality(room_assignment);
  room_assignment.def("__repr__", [](const rooms::RoomAssignment& self) -> std::string {
    std::string output = "RoomAssignment(";
    bool first = true;
    append_repr_field(output, first, "found", nb::cast(self.found()));
    append_repr_field(output, first, "status", nb::cast(self.status));
    append_repr_field(output, first, "room_count", nb::cast(self.room_count()));
    append_repr_field(output, first, "extra_locations", nb::cast(self.extra_locations));
    append_repr_field(output, first, "unused_capacity", nb::cast(self.unused_capacity));
    append_repr_field(output, first, "elapsed_seconds", nb::cast(self.elapsed_seconds));
    output += ')';
    return output;
  });
  room_assignment.def("to_dict", [](const rooms::RoomAssignment& self) -> nb::dict {
    nb::dict result;
    result["found"] = self.found();
    result["status"] = status_name(self.status);
    result["room_count"] = self.room_count();
    result["extra_locations"] = self.extra_locations;
    result["unused_capacity"] = self.unused_capacity;
    result["elapsed_seconds"] = finite_or_none(self.elapsed_seconds);
    nb::list rooms_by_section;
    for (int section_index = 0; section_index < self.rooms_by_section.num_rows(); ++section_index) {
      rooms_by_section.append(nb::cast(self.rooms_by_section[section_index]));
    }
    result["rooms_by_section"] = std::move(rooms_by_section);
    return result;
  });
}

void bind_solvers(nb::module_& module) {
  bind_slot_constructor<slots::ConstructionParams>(module, "construct_slots", &slots::construct_slots, "construction_params");
  bind_slot_constructor<aco::Params>(module, "solve_slots_aco", &aco::solve, "aco_params");

  bind_slot_improver<local_search::Params>(module, "improve_slots", &local_search::improve, "ls_params");
  bind_slot_improver<tabu_search::Params>(module, "improve_slots_tabu", &tabu_search::improve, "tabu_params");
  bind_slot_improver<simulated_annealing::Params>(module, "improve_slots_sa", &simulated_annealing::improve, "sa_params");
  bind_slot_improver<late_acceptance::Params>(module, "improve_slots_lahc", &late_acceptance::improve, "lahc_params");
  bind_slot_improver<great_deluge::Params>(module, "improve_slots_gd", &great_deluge::improve, "gd_params");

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

  module.def("validate_schedule", &cetp::validate_schedule, "problem"_a, "schedule"_a, nb::call_guard<nb::gil_scoped_release>());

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
  module.doc() = "Some metaheuristic approaches for the Capacitated Examination Timetabling Problem (CETP).";
  bind_models(module);
  bind_params(module);
  bind_results(module);
  bind_solvers(module);
}

// NOLINTEND(modernize-use-designated-initializers)
