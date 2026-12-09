#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/nb_defs.h>
#include <nanobind/stl/detail/nb_list.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "evaluation/params.hpp"
#include "evaluation/slot_evaluator.hpp"
#include "exam.hpp"
#include "problem_data.hpp"
#include "room.hpp"
#include "rooms/params.hpp"
#include "rooms/room_allocator.hpp"
#include "rooms/room_assignment.hpp"
#include "schedule_validation.hpp"
#include "slots/aco/ant_colony.hpp"
#include "slots/aco/params.hpp"
#include "slots/construction.hpp"
#include "slots/great_deluge/great_deluge.hpp"
#include "slots/great_deluge/params.hpp"
#include "slots/late_acceptance/late_acceptance.hpp"
#include "slots/late_acceptance/params.hpp"
#include "slots/local_search/local_search.hpp"
#include "slots/local_search/params.hpp"
#include "slots/search_budget.hpp"
#include "slots/simulated_annealing/params.hpp"
#include "slots/simulated_annealing/simulated_annealing.hpp"
#include "slots/slot_result.hpp"
#include "slots/tabu_search/params.hpp"
#include "slots/tabu_search/tabu_search.hpp"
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
void bind_slot_constructor(
    nb::module_& module,
    const char* name,
    SolveFunction solve_function,
    const char* params_argument_name
) {
  auto wrapped = [solve_function](
                     const cetp::ProblemData& problem,
                     Params params,
                     evaluation::Params eval_params,
                     slots::SearchBudget budget,
                     uint64_t base_seed,
                     const nb::object& python_callback
                 ) -> slots::SlotResult {
    // Construct callback while GIL is held so `release` re-acquires GIL before destruction.
    slots::SlotProgressCallback callback = make_progress_callback(python_callback);
    nb::gil_scoped_release release;
    return solve_function(problem, params, eval_params, budget, base_seed, callback);
  };
  module.def(
      name,
      wrapped,
      "problem"_a,
      nb::arg(params_argument_name) = Params{},
      "eval_params"_a = evaluation::Params{},
      nb::kw_only(),
      "budget"_a = slots::SearchBudget(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      "callback"_a = nb::none()
  );
}

template <typename Params, typename ImproveFunction>
void bind_slot_improver(
    nb::module_& module,
    const char* name,
    ImproveFunction improve_function,
    const char* params_argument_name
) {
  auto wrapped = [improve_function](
                     const cetp::ProblemData& problem,
                     const Vector<int>& schedule,
                     Params params,
                     evaluation::Params eval_params,
                     slots::SearchBudget budget,
                     uint64_t base_seed,
                     const nb::object& python_callback
                 ) -> slots::SlotResult {
    slots::SlotProgressCallback callback = make_progress_callback(python_callback);
    nb::gil_scoped_release release;
    return improve_function(problem, schedule, params, eval_params, budget, base_seed, callback);
  };
  module.def(
      name,
      wrapped,
      "problem"_a,
      "schedule"_a,
      nb::arg(params_argument_name) = Params{},
      "eval_params"_a = evaluation::Params{},
      nb::kw_only(),
      "budget"_a = slots::SearchBudget(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      "callback"_a = nb::none()
  );
}

template <typename Params>
auto bind_params_class(nb::module_& module, const char* name) -> nb::class_<Params> {
  auto bound = nb::class_<Params>(module, name);
  bound.def("__copy__", [](const Params& self) -> Params { return self; });
  bound.def("__deepcopy__", [](const Params& self, const nb::object&) -> Params { return self; });
  return bound;
}

template <typename Params>
auto bind_trajectory_params_class(nb::module_& module, const char* name) -> nb::class_<Params> {
  auto bound = bind_params_class<Params>(module, name);
  bound.def_prop_rw("prob_1_move", &Params::prob_1_move, &Params::set_prob_1_move);
  bound.def_prop_rw("prob_kempe", &Params::prob_kempe, &Params::set_prob_kempe);
  bound.def_prop_rw("guided_prob", &Params::guided_prob, &Params::set_guided_prob);
  bound.def("set_move_probs", &Params::set_move_probs, "prob_1_move"_a, "prob_kempe"_a);
  return bound;
}

void bind_models(nb::module_& module) {
  auto exam_section = nb::class_<cetp::ExamSection>(module, "ExamSection");
  exam_section.def(
      nb::init<std::string, Vector<std::string>, Vector<std::string>>(),
      "code"_a,
      "students"_a,
      "feasible_rooms"_a
  );
  exam_section.def_ro("code", &cetp::ExamSection::code);
  exam_section.def_ro("students", &cetp::ExamSection::students);
  exam_section.def_ro("feasible_rooms", &cetp::ExamSection::feasible_rooms);

  auto exam = nb::class_<cetp::Exam>(module, "Exam");
  exam.def(
      nb::init<std::string, int, Vector<cetp::ExamSection>, Vector<int64_t>>(),
      "code"_a,
      "credits"_a,
      "sections"_a,
      "feasible_timestamps"_a
  );
  exam.def_ro("code", &cetp::Exam::code);
  exam.def_ro("credits", &cetp::Exam::credits);
  exam.def_ro("student_count", &cetp::Exam::student_count);
  exam.def_ro("sections", &cetp::Exam::sections);
  exam.def_ro("feasible_timestamps", &cetp::Exam::feasible_timestamps);

  auto room = nb::class_<cetp::Room>(module, "Room");
  room.def(
      nb::init<std::string, int, std::string>(),
      "code"_a,
      "capacity"_a,
      "location"_a = "default"
  );
  room.def_prop_ro("code", &cetp::Room::code);
  room.def_prop_ro("capacity", &cetp::Room::capacity);
  room.def_prop_ro("location", &cetp::Room::location);

  auto problem = nb::class_<cetp::ProblemData>(module, "ProblemData");
  problem
      .def(nb::init<const Vector<cetp::Exam>&, const Vector<cetp::Room>&>(), "exams"_a, "rooms"_a);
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
  auto bound = bind_params_class<Params>(module, "EvalParams");
  bound.def(
      nb::new_([](double penalty_decay_base) -> Params {
        Params params;
        params.set_penalty_decay_base(penalty_decay_base);
        return params;
      }),
      "penalty_decay_base"_a = defaults.penalty_decay_base()
  );
  bound.def_prop_rw(
      "penalty_decay_base",
      &Params::penalty_decay_base,
      &Params::set_penalty_decay_base
  );
}

void bind_search_budget(nb::module_& module) {
  using Budget = slots::SearchBudget;
  auto bound = bind_params_class<Budget>(module, "SearchBudget");
  bound.def(nb::init<std::optional<double>>(), "time_limit"_a = std::nullopt);
  bound.def_prop_rw("time_limit", &Budget::time_limit, &Budget::set_time_limit);
}

void bind_construction_params(nb::module_& module) {
  using Params = slots::ConstructionParams;
  const Params defaults;
  auto bound = bind_params_class<Params>(module, "ConstructionParams");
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
      "candidate_list_size",
      &Params::candidate_list_size,
      &Params::set_candidate_list_size
  );
  bound.def_prop_rw("max_retries", &Params::max_retries, &Params::set_max_retries);
}

void bind_aco_params(nb::module_& module) {
  using Params = aco::Params;
  const Params defaults;
  auto bound = bind_params_class<Params>(module, "AcoParams");
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](std::optional<int> num_iters,
             int num_ants,
             double alpha,
             double beta,
             double rho,
             double tau_min,
             double tau_max,
             int max_retries,
             int num_workers,
             double incumbent_prob,
             std::optional<int> stagnation_limit,
             int local_search_steps) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_num_iters(num_iters);
            params.set_num_ants(num_ants);
            params.set_alpha(alpha);
            params.set_beta(beta);
            params.set_rho(rho);
            params.set_tau_bounds(tau_min, tau_max);
            params.set_max_retries(max_retries);
            params.set_num_workers(num_workers);
            params.set_incumbent_prob(incumbent_prob);
            params.set_stagnation_limit(stagnation_limit);
            params.set_local_search_steps(local_search_steps);
            return params;
          }
      ),
      "num_iters"_a = defaults.num_iters(),
      "num_ants"_a = defaults.num_ants(),
      "alpha"_a = defaults.alpha(),
      "beta"_a = defaults.beta(),
      "rho"_a = defaults.rho(),
      "tau_min"_a = defaults.tau_min(),
      "tau_max"_a = defaults.tau_max(),
      "max_retries"_a = defaults.max_retries(),
      "num_workers"_a = defaults.num_workers(),
      "incumbent_prob"_a = defaults.incumbent_prob(),
      "stagnation_limit"_a = defaults.stagnation_limit(),
      "local_search_steps"_a = defaults.local_search_steps()
  );
  bound.def_prop_rw("num_iters", &Params::num_iters, &Params::set_num_iters);
  bound.def_prop_rw("num_ants", &Params::num_ants, &Params::set_num_ants);
  bound.def_prop_rw("alpha", &Params::alpha, &Params::set_alpha);
  bound.def_prop_rw("beta", &Params::beta, &Params::set_beta);
  bound.def_prop_rw("rho", &Params::rho, &Params::set_rho);
  bound.def_prop_rw("tau_min", &Params::tau_min, &Params::set_tau_min);
  bound.def_prop_rw("tau_max", &Params::tau_max, &Params::set_tau_max);
  bound.def_prop_rw("max_retries", &Params::max_retries, &Params::set_max_retries);
  bound.def_prop_rw("num_workers", &Params::num_workers, &Params::set_num_workers);
  bound.def_prop_rw("incumbent_prob", &Params::incumbent_prob, &Params::set_incumbent_prob);
  bound.def_prop_rw("stagnation_limit", &Params::stagnation_limit, &Params::set_stagnation_limit);
  bound.def_prop_rw(
      "local_search_steps",
      &Params::local_search_steps,
      &Params::set_local_search_steps
  );
  bound.def("set_tau_bounds", &Params::set_tau_bounds, "tau_min"_a, "tau_max"_a);
}

void bind_local_search_params(nb::module_& module) {
  using Params = local_search::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(module, "LsParams");
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](double prob_1_move,
             double prob_kempe,
             std::optional<int> max_improvements,
             std::optional<int> patience,
             bool systematic,
             double guided_prob) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_move_probs(prob_1_move, prob_kempe);
            params.set_max_improvements(max_improvements);
            params.set_patience(patience);
            params.set_systematic(systematic);
            params.set_guided_prob(guided_prob);
            return params;
          }
      ),
      "prob_1_move"_a = defaults.prob_1_move(),
      "prob_kempe"_a = defaults.prob_kempe(),
      "max_improvements"_a = defaults.max_improvements(),
      "patience"_a = defaults.patience(),
      "systematic"_a = defaults.systematic(),
      "guided_prob"_a = defaults.guided_prob()
  );
  bound.def_prop_rw("max_improvements", &Params::max_improvements, &Params::set_max_improvements);
  bound.def_prop_rw("patience", &Params::patience, &Params::set_patience);
  bound.def_prop_rw("systematic", &Params::systematic, &Params::set_systematic);
}

void bind_tabu_params(nb::module_& module) {
  using Params = tabu_search::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(module, "TabuParams");
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](std::optional<int> num_iters,
             int min_tenure,
             int max_tenure,
             int candidate_list_size,
             double prob_1_move,
             double prob_kempe,
             std::optional<int> diversification_patience,
             bool reactive_tenure,
             double guided_prob) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_num_iters(num_iters);
            params.set_tenure_bounds(min_tenure, max_tenure);
            params.set_candidate_list_size(candidate_list_size);
            params.set_move_probs(prob_1_move, prob_kempe);
            params.set_diversification_patience(diversification_patience);
            params.set_reactive_tenure(reactive_tenure);
            params.set_guided_prob(guided_prob);
            return params;
          }
      ),
      "num_iters"_a = defaults.num_iters(),
      "min_tenure"_a = defaults.min_tenure(),
      "max_tenure"_a = defaults.max_tenure(),
      "candidate_list_size"_a = defaults.candidate_list_size(),
      "prob_1_move"_a = defaults.prob_1_move(),
      "prob_kempe"_a = defaults.prob_kempe(),
      "diversification_patience"_a = defaults.diversification_patience(),
      "reactive_tenure"_a = defaults.reactive_tenure(),
      "guided_prob"_a = defaults.guided_prob()
  );
  bound.def_prop_rw("num_iters", &Params::num_iters, &Params::set_num_iters);
  bound.def_prop_rw("min_tenure", &Params::min_tenure, &Params::set_min_tenure);
  bound.def_prop_rw("max_tenure", &Params::max_tenure, &Params::set_max_tenure);
  bound.def_prop_rw(
      "candidate_list_size",
      &Params::candidate_list_size,
      &Params::set_candidate_list_size
  );
  bound.def_prop_rw(
      "diversification_patience",
      &Params::diversification_patience,
      &Params::set_diversification_patience
  );
  bound.def_prop_rw("reactive_tenure", &Params::reactive_tenure, &Params::set_reactive_tenure);
  bound.def("set_tenure_bounds", &Params::set_tenure_bounds, "min_tenure"_a, "max_tenure"_a);
}

void bind_simulated_annealing_params(nb::module_& module) {
  using Params = simulated_annealing::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(module, "SaParams");
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](std::optional<int> num_iters,
             double initial_temp,
             std::optional<double> cooling_rate,
             double min_temp,
             double prob_1_move,
             double prob_kempe,
             bool auto_initial_temp,
             double initial_acceptance_prob,
             std::optional<int> reheat_patience,
             double reheat_factor,
             double guided_prob) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_num_iters(num_iters);
            params.set_temp_bounds(min_temp, initial_temp);
            params.set_cooling_rate(cooling_rate);
            params.set_move_probs(prob_1_move, prob_kempe);
            params.set_auto_initial_temp(auto_initial_temp);
            params.set_initial_acceptance_prob(initial_acceptance_prob);
            params.set_reheat_patience(reheat_patience);
            params.set_reheat_factor(reheat_factor);
            params.set_guided_prob(guided_prob);
            return params;
          }
      ),
      "num_iters"_a = defaults.num_iters(),
      "initial_temp"_a = defaults.initial_temp(),
      "cooling_rate"_a = defaults.cooling_rate(),
      "min_temp"_a = defaults.min_temp(),
      "prob_1_move"_a = defaults.prob_1_move(),
      "prob_kempe"_a = defaults.prob_kempe(),
      "auto_initial_temp"_a = defaults.auto_initial_temp(),
      "initial_acceptance_prob"_a = defaults.initial_acceptance_prob(),
      "reheat_patience"_a = defaults.reheat_patience(),
      "reheat_factor"_a = defaults.reheat_factor(),
      "guided_prob"_a = defaults.guided_prob()
  );
  bound.def_prop_rw("num_iters", &Params::num_iters, &Params::set_num_iters);
  bound.def_prop_rw("initial_temp", &Params::initial_temp, &Params::set_initial_temp);
  bound.def_prop_rw("cooling_rate", &Params::cooling_rate, &Params::set_cooling_rate);
  bound.def_prop_rw("min_temp", &Params::min_temp, &Params::set_min_temp);
  bound
      .def_prop_rw("auto_initial_temp", &Params::auto_initial_temp, &Params::set_auto_initial_temp);
  bound.def_prop_rw(
      "initial_acceptance_prob",
      &Params::initial_acceptance_prob,
      &Params::set_initial_acceptance_prob
  );
  bound.def_prop_rw("reheat_patience", &Params::reheat_patience, &Params::set_reheat_patience);
  bound.def_prop_rw("reheat_factor", &Params::reheat_factor, &Params::set_reheat_factor);
  bound.def("set_temp_bounds", &Params::set_temp_bounds, "min_temp"_a, "initial_temp"_a);
}

void bind_late_acceptance_params(nb::module_& module) {
  using Params = late_acceptance::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(module, "LahcParams");
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](std::optional<int> num_iters,
             int history_length,
             double prob_1_move,
             double prob_kempe,
             std::optional<int> restart_patience,
             double guided_prob) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_num_iters(num_iters);
            params.set_history_length(history_length);
            params.set_move_probs(prob_1_move, prob_kempe);
            params.set_restart_patience(restart_patience);
            params.set_guided_prob(guided_prob);
            return params;
          }
      ),
      "num_iters"_a = defaults.num_iters(),
      "history_length"_a = defaults.history_length(),
      "prob_1_move"_a = defaults.prob_1_move(),
      "prob_kempe"_a = defaults.prob_kempe(),
      "restart_patience"_a = defaults.restart_patience(),
      "guided_prob"_a = defaults.guided_prob()
  );
  bound.def_prop_rw("num_iters", &Params::num_iters, &Params::set_num_iters);
  bound.def_prop_rw("history_length", &Params::history_length, &Params::set_history_length);
  bound.def_prop_rw("restart_patience", &Params::restart_patience, &Params::set_restart_patience);
}

void bind_great_deluge_params(nb::module_& module) {
  using Params = great_deluge::Params;
  const Params defaults;
  auto bound = bind_trajectory_params_class<Params>(module, "GdParams");
  bound.def(
      // NOLINTBEGIN(bugprone-easily-swappable-parameters)
      nb::new_(
          [](std::optional<int> num_iters,
             double initial_level_factor,
             double flexibility,
             double prob_1_move,
             double prob_kempe,
             double final_level_factor,
             double decay_exponent,
             std::optional<int> reheat_patience,
             double guided_prob) -> Params {
            // NOLINTEND(bugprone-easily-swappable-parameters)
            Params params;
            params.set_num_iters(num_iters);
            params.set_initial_level_factor(initial_level_factor);
            params.set_flexibility(flexibility);
            params.set_move_probs(prob_1_move, prob_kempe);
            params.set_final_level_factor(final_level_factor);
            params.set_decay_exponent(decay_exponent);
            params.set_reheat_patience(reheat_patience);
            params.set_guided_prob(guided_prob);
            return params;
          }
      ),
      "num_iters"_a = defaults.num_iters(),
      "initial_level_factor"_a = defaults.initial_level_factor(),
      "flexibility"_a = defaults.flexibility(),
      "prob_1_move"_a = defaults.prob_1_move(),
      "prob_kempe"_a = defaults.prob_kempe(),
      "final_level_factor"_a = defaults.final_level_factor(),
      "decay_exponent"_a = defaults.decay_exponent(),
      "reheat_patience"_a = defaults.reheat_patience(),
      "guided_prob"_a = defaults.guided_prob()
  );
  bound.def_prop_rw("num_iters", &Params::num_iters, &Params::set_num_iters);
  bound.def_prop_rw(
      "initial_level_factor",
      &Params::initial_level_factor,
      &Params::set_initial_level_factor
  );
  bound.def_prop_rw(
      "final_level_factor",
      &Params::final_level_factor,
      &Params::set_final_level_factor
  );
  bound.def_prop_rw("flexibility", &Params::flexibility, &Params::set_flexibility);
  bound.def_prop_rw("decay_exponent", &Params::decay_exponent, &Params::set_decay_exponent);
  bound.def_prop_rw("reheat_patience", &Params::reheat_patience, &Params::set_reheat_patience);
}

void bind_room_params(nb::module_& module) {
  using Params = rooms::Params;
  const Params defaults;
  auto bound = bind_params_class<Params>(module, "RoomAssignmentParams");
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
  room_assignment
      .def("rooms_for_section", &rooms::RoomAssignment::rooms_for_section, "section_id"_a);
}

void bind_solvers(nb::module_& module) {
  bind_slot_constructor<slots::ConstructionParams>(
      module,
      "construct_slots",
      &slots::construct_slots,
      "construction_params"
  );
  bind_slot_constructor<aco::Params>(module, "solve_slots_aco", &aco::solve, "aco_params");

  bind_slot_improver<local_search::Params>(
      module,
      "improve_slots",
      &local_search::improve,
      "ls_params"
  );
  bind_slot_improver<tabu_search::Params>(
      module,
      "improve_slots_tabu",
      &tabu_search::improve,
      "tabu_params"
  );
  bind_slot_improver<simulated_annealing::Params>(
      module,
      "improve_slots_sa",
      &simulated_annealing::improve,
      "sa_params"
  );
  bind_slot_improver<late_acceptance::Params>(
      module,
      "improve_slots_lahc",
      &late_acceptance::improve,
      "lahc_params"
  );
  bind_slot_improver<great_deluge::Params>(
      module,
      "improve_slots_gd",
      &great_deluge::improve,
      "gd_params"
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
      "validate_schedule",
      &cetp::validate_schedule,
      "problem"_a,
      "schedule"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "evaluate_schedule",
      &evaluation::evaluate_schedule,
      "problem"_a,
      "schedule"_a,
      "eval_params"_a = evaluation::Params{},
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
