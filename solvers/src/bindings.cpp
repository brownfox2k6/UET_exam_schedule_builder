#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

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
  module.def(
      name,
      [solve_function](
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
      },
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
  module.def(
      name,
      [improve_function](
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
        return improve_function(
            problem,
            schedule,
            params,
            eval_params,
            budget,
            base_seed,
            callback
        );
      },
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

template <typename TargetClass>
void bind_copy_methods(nb::class_<TargetClass>& bound_class) {
  bound_class.def(
                 "__copy__",
                 [](const TargetClass& self) -> TargetClass { return self; }
  ).def("__deepcopy__", [](const TargetClass& self, const nb::object&) -> TargetClass {
    return self;
  });
}

template <typename Params>
void bind_move_probability_methods(nb::class_<Params>& bound_class) {
  bound_class.def_prop_rw("prob_1_move", &Params::prob_1_move, &Params::set_prob_1_move)
      .def_prop_rw("prob_kempe", &Params::prob_kempe, &Params::set_prob_kempe)
      .def_prop_rw("guided_prob", &Params::guided_prob, &Params::set_guided_prob)
      .def("set_move_probs", &Params::set_move_probs, "prob_1_move"_a, "prob_kempe"_a);
}

void bind_models(nb::module_& module) {
  nb::class_<cetp::ExamSection>(module, "ExamSection")
      .def(
          nb::init<std::string, Vector<std::string>, Vector<std::string>>(),
          "code"_a,
          "students"_a,
          "feasible_rooms"_a
      )
      .def_ro("code", &cetp::ExamSection::code)
      .def_ro("students", &cetp::ExamSection::students)
      .def_ro("feasible_rooms", &cetp::ExamSection::feasible_rooms);

  nb::class_<cetp::Exam>(module, "Exam")
      .def(
          nb::init<std::string, int, Vector<cetp::ExamSection>, Vector<int64_t>>(),
          "code"_a,
          "credits"_a,
          "sections"_a,
          "feasible_timestamps"_a
      )
      .def_ro("code", &cetp::Exam::code)
      .def_ro("credits", &cetp::Exam::credits)
      .def_ro("student_count", &cetp::Exam::student_count)
      .def_ro("sections", &cetp::Exam::sections)
      .def_ro("feasible_timestamps", &cetp::Exam::feasible_timestamps);

  nb::class_<cetp::Room>(module, "Room")
      .def(
          nb::init<std::string, int, std::string>(),
          "code"_a,
          "capacity"_a,
          "location"_a = "default"
      )
      .def_prop_ro("code", &cetp::Room::code)
      .def_prop_ro("capacity", &cetp::Room::capacity)
      .def_prop_ro("location", &cetp::Room::location);

  nb::class_<cetp::ProblemData>(module, "ProblemData")
      .def(nb::init<const Vector<cetp::Exam>&, const Vector<cetp::Room>&>(), "exams"_a, "rooms"_a)
      .def_ro("num_exams", &cetp::ProblemData::num_exams)
      .def_ro("num_slots", &cetp::ProblemData::num_slots)
      .def_ro("num_rooms", &cetp::ProblemData::num_rooms)
      .def_ro("num_locations", &cetp::ProblemData::num_locations)
      .def_ro("num_room_pools", &cetp::ProblemData::num_room_pools)
      .def_ro("num_sections", &cetp::ProblemData::num_sections)
      .def_ro("num_students", &cetp::ProblemData::num_students)
      .def_ro("num_enrollments", &cetp::ProblemData::num_enrollments)
      .def_ro("total_room_capacity", &cetp::ProblemData::total_room_capacity)
      .def_ro("exam_codes", &cetp::ProblemData::exam_codes)
      .def_ro("section_codes", &cetp::ProblemData::section_codes)
      .def_ro("room_codes", &cetp::ProblemData::room_codes)
      .def_ro("location_names", &cetp::ProblemData::location_names)
      .def_ro("student_codes", &cetp::ProblemData::student_codes)
      .def_ro("slot_timestamps", &cetp::ProblemData::slot_timestamps)
      .def_ro("section_to_exam", &cetp::ProblemData::section_to_exam);
}

void bind_params(nb::module_& module) {
  const evaluation::Params default_eval_params;
  auto eval_params = nb::class_<evaluation::Params>(module, "EvalParams")
                         .def(
                             "__init__",
                             [](evaluation::Params* self, double penalty_decay_base) {
                               new (self) evaluation::Params();
                               self->set_penalty_decay_base(penalty_decay_base);
                             },
                             "penalty_decay_base"_a = default_eval_params.penalty_decay_base()
                         )
                         .def_prop_rw(
                             "penalty_decay_base",
                             &evaluation::Params::penalty_decay_base,
                             &evaluation::Params::set_penalty_decay_base
                         );
  bind_copy_methods(eval_params);

  auto search_budget = nb::class_<slots::SearchBudget>(module, "SearchBudget")
                           .def(nb::init<std::optional<double>>(), "time_limit"_a = std::nullopt)
                           .def_prop_rw(
                               "time_limit",
                               &slots::SearchBudget::time_limit,
                               &slots::SearchBudget::set_time_limit
                           );
  bind_copy_methods(search_budget);

  const slots::ConstructionParams default_construction_params;
  auto construction_params =
      nb::class_<slots::ConstructionParams>(module, "ConstructionParams")
          .def(
              "__init__",
              [](slots::ConstructionParams* self,
                 int candidate_list_size,
                 std::optional<int> max_retries) -> void {
                new (self) slots::ConstructionParams();
                self->set_candidate_list_size(candidate_list_size);
                self->set_max_retries(max_retries);
              },
              "candidate_list_size"_a = default_construction_params.candidate_list_size(),
              "max_retries"_a = default_construction_params.max_retries()
          )
          .def_prop_rw(
              "candidate_list_size",
              &slots::ConstructionParams::candidate_list_size,
              &slots::ConstructionParams::set_candidate_list_size
          )
          .def_prop_rw(
              "max_retries",
              &slots::ConstructionParams::max_retries,
              &slots::ConstructionParams::set_max_retries
          );
  bind_copy_methods(construction_params);

  const aco::Params default_aco_params;
  auto aco_params =
      nb::class_<aco::Params>(module, "AcoParams")
          .def(
              "__init__",
              // NOLINTBEGIN(bugprone-easily-swappable-parameters)
              [](aco::Params* self,
                 std::optional<int> num_iters,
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
                 int local_search_steps) -> void {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                new (self) aco::Params();
                self->set_num_iters(num_iters);
                self->set_num_ants(num_ants);
                self->set_alpha(alpha);
                self->set_beta(beta);
                self->set_rho(rho);
                self->set_tau_bounds(tau_min, tau_max);
                self->set_max_retries(max_retries);
                self->set_num_workers(num_workers);
                self->set_incumbent_prob(incumbent_prob);
                self->set_stagnation_limit(stagnation_limit);
                self->set_local_search_steps(local_search_steps);
              },
              "num_iters"_a = default_aco_params.num_iters(),
              "num_ants"_a = default_aco_params.num_ants(),
              "alpha"_a = default_aco_params.alpha(),
              "beta"_a = default_aco_params.beta(),
              "rho"_a = default_aco_params.rho(),
              "tau_min"_a = default_aco_params.tau_min(),
              "tau_max"_a = default_aco_params.tau_max(),
              "max_retries"_a = default_aco_params.max_retries(),
              "num_workers"_a = default_aco_params.num_workers(),
              "incumbent_prob"_a = default_aco_params.incumbent_prob(),
              "stagnation_limit"_a = default_aco_params.stagnation_limit(),
              "local_search_steps"_a = default_aco_params.local_search_steps()
          )
          .def_prop_rw("num_iters", &aco::Params::num_iters, &aco::Params::set_num_iters)
          .def_prop_rw("num_ants", &aco::Params::num_ants, &aco::Params::set_num_ants)
          .def_prop_rw("alpha", &aco::Params::alpha, &aco::Params::set_alpha)
          .def_prop_rw("beta", &aco::Params::beta, &aco::Params::set_beta)
          .def_prop_rw("rho", &aco::Params::rho, &aco::Params::set_rho)
          .def_prop_rw("tau_min", &aco::Params::tau_min, &aco::Params::set_tau_min)
          .def_prop_rw("tau_max", &aco::Params::tau_max, &aco::Params::set_tau_max)
          .def_prop_rw("max_retries", &aco::Params::max_retries, &aco::Params::set_max_retries)
          .def_prop_rw("num_workers", &aco::Params::num_workers, &aco::Params::set_num_workers)
          .def_prop_rw(
              "incumbent_prob",
              &aco::Params::incumbent_prob,
              &aco::Params::set_incumbent_prob
          )
          .def_prop_rw(
              "stagnation_limit",
              &aco::Params::stagnation_limit,
              &aco::Params::set_stagnation_limit
          )
          .def_prop_rw(
              "local_search_steps",
              &aco::Params::local_search_steps,
              &aco::Params::set_local_search_steps
          )
          .def("set_tau_bounds", &aco::Params::set_tau_bounds, "tau_min"_a, "tau_max"_a);
  bind_copy_methods(aco_params);

  const local_search::Params default_local_search_params;
  auto ls_params = nb::class_<local_search::Params>(module, "LsParams")
                       .def(
                           "__init__",
                           // NOLINTBEGIN(bugprone-easily-swappable-parameters)
                           [](local_search::Params* self,
                              double prob_1_move,
                              double prob_kempe,
                              std::optional<int> max_improvements,
                              std::optional<int> patience,
                              bool systematic,
                              double guided_prob) -> void {
                             // NOLINTEND(bugprone-easily-swappable-parameters)
                             new (self) local_search::Params();
                             self->set_move_probs(prob_1_move, prob_kempe);
                             self->set_max_improvements(max_improvements);
                             self->set_patience(patience);
                             self->set_systematic(systematic);
                             self->set_guided_prob(guided_prob);
                           },
                           "prob_1_move"_a = default_local_search_params.prob_1_move(),
                           "prob_kempe"_a = default_local_search_params.prob_kempe(),
                           "max_improvements"_a = default_local_search_params.max_improvements(),
                           "patience"_a = default_local_search_params.patience(),
                           "systematic"_a = default_local_search_params.systematic(),
                           "guided_prob"_a = default_local_search_params.guided_prob()
                       )
                       .def_prop_rw(
                           "max_improvements",
                           &local_search::Params::max_improvements,
                           &local_search::Params::set_max_improvements
                       )
                       .def_prop_rw(
                           "patience",
                           &local_search::Params::patience,
                           &local_search::Params::set_patience
                       )
                       .def_prop_rw(
                           "systematic",
                           &local_search::Params::systematic,
                           &local_search::Params::set_systematic
                       );
  bind_move_probability_methods(ls_params);
  bind_copy_methods(ls_params);

  const tabu_search::Params default_tabu_params;
  auto tabu_params =
      nb::class_<tabu_search::Params>(module, "TabuParams")
          .def(
              "__init__",
              // NOLINTBEGIN(bugprone-easily-swappable-parameters)
              [](tabu_search::Params* self,
                 std::optional<int> num_iters,
                 int min_tenure,
                 int max_tenure,
                 int candidate_list_size,
                 double prob_1_move,
                 double prob_kempe,
                 std::optional<int> diversification_patience,
                 bool reactive_tenure,
                 double guided_prob) -> void {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                new (self) tabu_search::Params();
                self->set_num_iters(num_iters);
                self->set_tenure_bounds(min_tenure, max_tenure);
                self->set_candidate_list_size(candidate_list_size);
                self->set_move_probs(prob_1_move, prob_kempe);
                self->set_diversification_patience(diversification_patience);
                self->set_reactive_tenure(reactive_tenure);
                self->set_guided_prob(guided_prob);
              },
              "num_iters"_a = default_tabu_params.num_iters(),
              "min_tenure"_a = default_tabu_params.min_tenure(),
              "max_tenure"_a = default_tabu_params.max_tenure(),
              "candidate_list_size"_a = default_tabu_params.candidate_list_size(),
              "prob_1_move"_a = default_tabu_params.prob_1_move(),
              "prob_kempe"_a = default_tabu_params.prob_kempe(),
              "diversification_patience"_a = default_tabu_params.diversification_patience(),
              "reactive_tenure"_a = default_tabu_params.reactive_tenure(),
              "guided_prob"_a = default_tabu_params.guided_prob()
          )
          .def_prop_rw(
              "num_iters",
              &tabu_search::Params::num_iters,
              &tabu_search::Params::set_num_iters
          )
          .def_prop_rw(
              "min_tenure",
              &tabu_search::Params::min_tenure,
              &tabu_search::Params::set_min_tenure
          )
          .def_prop_rw(
              "max_tenure",
              &tabu_search::Params::max_tenure,
              &tabu_search::Params::set_max_tenure
          )
          .def_prop_rw(
              "candidate_list_size",
              &tabu_search::Params::candidate_list_size,
              &tabu_search::Params::set_candidate_list_size
          )
          .def_prop_rw(
              "diversification_patience",
              &tabu_search::Params::diversification_patience,
              &tabu_search::Params::set_diversification_patience
          )
          .def_prop_rw(
              "reactive_tenure",
              &tabu_search::Params::reactive_tenure,
              &tabu_search::Params::set_reactive_tenure
          )
          .def(
              "set_tenure_bounds",
              &tabu_search::Params::set_tenure_bounds,
              "min_tenure"_a,
              "max_tenure"_a
          );
  bind_move_probability_methods(tabu_params);
  bind_copy_methods(tabu_params);

  const simulated_annealing::Params default_sa_params;
  auto sa_params =
      nb::class_<simulated_annealing::Params>(module, "SaParams")
          .def(
              "__init__",
              // NOLINTBEGIN(bugprone-easily-swappable-parameters)
              [](simulated_annealing::Params* self,
                 std::optional<int> num_iters,
                 double initial_temp,
                 std::optional<double> cooling_rate,
                 double min_temp,
                 double prob_1_move,
                 double prob_kempe,
                 bool auto_initial_temp,
                 double initial_acceptance_prob,
                 std::optional<int> reheat_patience,
                 double reheat_factor,
                 double guided_prob) -> void {
                // NOLINTEND(bugprone-easily-swappable-parameters)
                new (self) simulated_annealing::Params();
                self->set_num_iters(num_iters);
                self->set_temp_bounds(min_temp, initial_temp);
                self->set_cooling_rate(cooling_rate);
                self->set_move_probs(prob_1_move, prob_kempe);
                self->set_auto_initial_temp(auto_initial_temp);
                self->set_initial_acceptance_prob(initial_acceptance_prob);
                self->set_reheat_patience(reheat_patience);
                self->set_reheat_factor(reheat_factor);
                self->set_guided_prob(guided_prob);
              },
              "num_iters"_a = default_sa_params.num_iters(),
              "initial_temp"_a = default_sa_params.initial_temp(),
              "cooling_rate"_a = default_sa_params.cooling_rate(),
              "min_temp"_a = default_sa_params.min_temp(),
              "prob_1_move"_a = default_sa_params.prob_1_move(),
              "prob_kempe"_a = default_sa_params.prob_kempe(),
              "auto_initial_temp"_a = default_sa_params.auto_initial_temp(),
              "initial_acceptance_prob"_a = default_sa_params.initial_acceptance_prob(),
              "reheat_patience"_a = default_sa_params.reheat_patience(),
              "reheat_factor"_a = default_sa_params.reheat_factor(),
              "guided_prob"_a = default_sa_params.guided_prob()
          )
          .def_prop_rw(
              "num_iters",
              &simulated_annealing::Params::num_iters,
              &simulated_annealing::Params::set_num_iters
          )
          .def_prop_rw(
              "initial_temp",
              &simulated_annealing::Params::initial_temp,
              &simulated_annealing::Params::set_initial_temp
          )
          .def_prop_rw(
              "cooling_rate",
              &simulated_annealing::Params::cooling_rate,
              &simulated_annealing::Params::set_cooling_rate
          )
          .def_prop_rw(
              "min_temp",
              &simulated_annealing::Params::min_temp,
              &simulated_annealing::Params::set_min_temp
          )
          .def_prop_rw(
              "auto_initial_temp",
              &simulated_annealing::Params::auto_initial_temp,
              &simulated_annealing::Params::set_auto_initial_temp
          )
          .def_prop_rw(
              "initial_acceptance_prob",
              &simulated_annealing::Params::initial_acceptance_prob,
              &simulated_annealing::Params::set_initial_acceptance_prob
          )
          .def_prop_rw(
              "reheat_patience",
              &simulated_annealing::Params::reheat_patience,
              &simulated_annealing::Params::set_reheat_patience
          )
          .def_prop_rw(
              "reheat_factor",
              &simulated_annealing::Params::reheat_factor,
              &simulated_annealing::Params::set_reheat_factor
          )
          .def(
              "set_temp_bounds",
              &simulated_annealing::Params::set_temp_bounds,
              "min_temp"_a,
              "initial_temp"_a
          );
  bind_move_probability_methods(sa_params);
  bind_copy_methods(sa_params);

  const late_acceptance::Params default_lahc_params;
  auto lahc_params = nb::class_<late_acceptance::Params>(module, "LahcParams")
                         .def(
                             "__init__",
                             // NOLINTBEGIN(bugprone-easily-swappable-parameters)
                             [](late_acceptance::Params* self,
                                std::optional<int> num_iters,
                                int history_length,
                                double prob_1_move,
                                double prob_kempe,
                                std::optional<int> restart_patience,
                                double guided_prob) -> void {
                               // NOLINTEND(bugprone-easily-swappable-parameters)
                               new (self) late_acceptance::Params();
                               self->set_num_iters(num_iters);
                               self->set_history_length(history_length);
                               self->set_move_probs(prob_1_move, prob_kempe);
                               self->set_restart_patience(restart_patience);
                               self->set_guided_prob(guided_prob);
                             },
                             "num_iters"_a = default_lahc_params.num_iters(),
                             "history_length"_a = default_lahc_params.history_length(),
                             "prob_1_move"_a = default_lahc_params.prob_1_move(),
                             "prob_kempe"_a = default_lahc_params.prob_kempe(),
                             "restart_patience"_a = default_lahc_params.restart_patience(),
                             "guided_prob"_a = default_lahc_params.guided_prob()
                         )
                         .def_prop_rw(
                             "num_iters",
                             &late_acceptance::Params::num_iters,
                             &late_acceptance::Params::set_num_iters
                         )
                         .def_prop_rw(
                             "history_length",
                             &late_acceptance::Params::history_length,
                             &late_acceptance::Params::set_history_length
                         )
                         .def_prop_rw(
                             "restart_patience",
                             &late_acceptance::Params::restart_patience,
                             &late_acceptance::Params::set_restart_patience
                         );
  bind_move_probability_methods(lahc_params);
  bind_copy_methods(lahc_params);

  const great_deluge::Params default_gd_params;
  auto gd_params = nb::class_<great_deluge::Params>(module, "GdParams")
                       .def(
                           "__init__",
                           // NOLINTBEGIN(bugprone-easily-swappable-parameters)
                           [](great_deluge::Params* self,
                              std::optional<int> num_iters,
                              double initial_level_factor,
                              double flexibility,
                              double prob_1_move,
                              double prob_kempe,
                              double final_level_factor,
                              double decay_exponent,
                              std::optional<int> reheat_patience,
                              double guided_prob) -> void {
                             // NOLINTEND(bugprone-easily-swappable-parameters)
                             new (self) great_deluge::Params();
                             self->set_num_iters(num_iters);
                             self->set_initial_level_factor(initial_level_factor);
                             self->set_flexibility(flexibility);
                             self->set_move_probs(prob_1_move, prob_kempe);
                             self->set_final_level_factor(final_level_factor);
                             self->set_decay_exponent(decay_exponent);
                             self->set_reheat_patience(reheat_patience);
                             self->set_guided_prob(guided_prob);
                           },
                           "num_iters"_a = default_gd_params.num_iters(),
                           "initial_level_factor"_a = default_gd_params.initial_level_factor(),
                           "flexibility"_a = default_gd_params.flexibility(),
                           "prob_1_move"_a = default_gd_params.prob_1_move(),
                           "prob_kempe"_a = default_gd_params.prob_kempe(),
                           "final_level_factor"_a = default_gd_params.final_level_factor(),
                           "decay_exponent"_a = default_gd_params.decay_exponent(),
                           "reheat_patience"_a = default_gd_params.reheat_patience(),
                           "guided_prob"_a = default_gd_params.guided_prob()
                       )
                       .def_prop_rw(
                           "num_iters",
                           &great_deluge::Params::num_iters,
                           &great_deluge::Params::set_num_iters
                       )
                       .def_prop_rw(
                           "initial_level_factor",
                           &great_deluge::Params::initial_level_factor,
                           &great_deluge::Params::set_initial_level_factor
                       )
                       .def_prop_rw(
                           "final_level_factor",
                           &great_deluge::Params::final_level_factor,
                           &great_deluge::Params::set_final_level_factor
                       )
                       .def_prop_rw(
                           "flexibility",
                           &great_deluge::Params::flexibility,
                           &great_deluge::Params::set_flexibility
                       )
                       .def_prop_rw(
                           "decay_exponent",
                           &great_deluge::Params::decay_exponent,
                           &great_deluge::Params::set_decay_exponent
                       )
                       .def_prop_rw(
                           "reheat_patience",
                           &great_deluge::Params::reheat_patience,
                           &great_deluge::Params::set_reheat_patience
                       );
  bind_move_probability_methods(gd_params);
  bind_copy_methods(gd_params);

  const rooms::Params default_room_params;
  auto room_params =
      nb::class_<rooms::Params>(module, "RoomAssignmentParams")
          .def(
              "__init__",
              [](rooms::Params* self, double slot_time_limit, int num_workers) -> void {
                new (self) rooms::Params();
                self->set_slot_time_limit(slot_time_limit);
                self->set_num_workers(num_workers);
              },
              "slot_time_limit"_a = default_room_params.slot_time_limit(),
              "num_workers"_a = default_room_params.num_workers()
          )
          .def_prop_rw(
              "slot_time_limit",
              &rooms::Params::slot_time_limit,
              &rooms::Params::set_slot_time_limit
          )
          .def_prop_rw("num_workers", &rooms::Params::num_workers, &rooms::Params::set_num_workers);
  bind_copy_methods(room_params);
}

void bind_results(nb::module_& module) {
  nb::class_<slots::ProgressPoint>(module, "ProgressPoint")
      .def(
          "__init__",
          [](slots::ProgressPoint* self, double elapsed_seconds, double penalty) -> void {
            new (self) slots::ProgressPoint{.elapsed_seconds = elapsed_seconds, .penalty = penalty};
          },
          "elapsed_seconds"_a = 0.0,
          "penalty"_a = INFINITY
      )
      .def_ro("elapsed_seconds", &slots::ProgressPoint::elapsed_seconds)
      .def_ro("penalty", &slots::ProgressPoint::penalty);

  nb::class_<slots::SlotResult>(module, "SlotResult")
      .def(
          "__init__",
          [](slots::SlotResult* self,
             Vector<int> schedule,
             double penalty,
             double elapsed_seconds,
             int64_t iterations,
             bool stopped_early,
             Vector<slots::ProgressPoint> history) -> void {
            new (self) slots::SlotResult{
                .schedule = std::move(schedule),
                .penalty = penalty,
                .elapsed_seconds = elapsed_seconds,
                .iterations = iterations,
                .stopped_early = stopped_early,
                .history = std::move(history),
            };
          },
          "schedule"_a = Vector<int>{},
          "penalty"_a = INFINITY,
          "elapsed_seconds"_a = 0.0,
          "iterations"_a = int64_t{0},
          "stopped_early"_a = false,
          "history"_a = Vector<slots::ProgressPoint>{}
      )
      .def_prop_ro("found", &slots::SlotResult::found)
      .def_ro("schedule", &slots::SlotResult::schedule)
      .def_ro("penalty", &slots::SlotResult::penalty)
      .def_ro("elapsed_seconds", &slots::SlotResult::elapsed_seconds)
      .def_ro("iterations", &slots::SlotResult::iterations)
      .def_ro("stopped_early", &slots::SlotResult::stopped_early)
      .def_ro("history", &slots::SlotResult::history);

  nb::enum_<rooms::RoomAssignmentStatus>(module, "RoomAssignmentStatus")
      .value("OPTIMAL", rooms::RoomAssignmentStatus::OPTIMAL)
      .value("FEASIBLE", rooms::RoomAssignmentStatus::FEASIBLE)
      .value("UNKNOWN", rooms::RoomAssignmentStatus::UNKNOWN)
      .value("INFEASIBLE", rooms::RoomAssignmentStatus::INFEASIBLE);

  nb::class_<rooms::RoomAssignment>(module, "RoomAssignment")
      .def_prop_ro("found", &rooms::RoomAssignment::found)
      .def_ro("status", &rooms::RoomAssignment::status)
      .def_prop_ro("room_count", &rooms::RoomAssignment::room_count)
      .def_ro("extra_locations", &rooms::RoomAssignment::extra_locations)
      .def_ro("unused_capacity", &rooms::RoomAssignment::unused_capacity)
      .def_ro("elapsed_seconds", &rooms::RoomAssignment::elapsed_seconds)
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

// NOLINTNEXTLINE(performance-unnecessary-value-param)
NB_MODULE(cetp_solvers, module) {
  module.doc() =
      "Some metaheuristic approaches for the Capacitated Examination Timetabling Problem (CETP).";
  bind_models(module);
  bind_params(module);
  bind_results(module);
  bind_solvers(module);
}
