#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "bindings/common.hpp"
#include "bindings/register.hpp"
#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "evaluation/params.hpp"
#include "evaluation/schedule_diagnostics.hpp"

namespace cetp::bindings {
namespace {

using nb::literals::operator""_a;

auto schedule_diagnostics_fields(const evaluation::ScheduleDiagnostics& self, bool json_safe)
    -> nb::dict {
  nb::dict fields;
  fields["proximity_penalty"] = to_python_double(self.proximity_penalty, json_safe);
  fields["high_load_penalty"] = to_python_double(self.high_load_penalty, json_safe);
  fields["total_penalty"] = to_python_double(self.total_penalty(), json_safe);
  fields["weighted_student_conflicts"] = self.weighted_student_conflicts;
  fields["conflicting_exam_pairs"] = self.conflicting_exam_pairs;
  fields["pool_violations"] = self.pool_violations;
  fields["ineligible_slot_assignments"] = self.ineligible_slot_assignments;
  fields["is_stage_1_feasible"] = self.is_stage_1_feasible();
  return fields;
}

}  // namespace

void bind_evaluation(nb::module_& module) {
  using Params = evaluation::Params;
  const Params defaults;
  auto params_class =
      bind_params_class<Params>(module, "EvaluationParams", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["penalty_decay_base"] = self.penalty_decay_base();
        result["max_penalty_days"] = self.max_penalty_days();
        result["high_load_penalty_weight"] = self.high_load_penalty_weight();
        result["high_load_threshold"] = self.high_load_threshold();
        return result;
      });
  params_class.def(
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
  params_class.def_prop_rw(
      "penalty_decay_base", &Params::penalty_decay_base, &Params::set_penalty_decay_base
  );
  params_class.def_prop_rw(
      "max_penalty_days", &Params::max_penalty_days, &Params::set_max_penalty_days
  );
  params_class.def_prop_rw(
      "high_load_penalty_weight",
      &Params::high_load_penalty_weight,
      &Params::set_high_load_penalty_weight
  );
  params_class.def_prop_rw(
      "high_load_threshold", &Params::high_load_threshold, &Params::set_high_load_threshold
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
      "weighted_student_conflicts", &evaluation::ScheduleDiagnostics::weighted_student_conflicts
  );
  schedule_diagnostics.def_ro(
      "conflicting_exam_pairs", &evaluation::ScheduleDiagnostics::conflicting_exam_pairs
  );
  schedule_diagnostics.def_ro("pool_violations", &evaluation::ScheduleDiagnostics::pool_violations);
  schedule_diagnostics.def_ro(
      "ineligible_slot_assignments", &evaluation::ScheduleDiagnostics::ineligible_slot_assignments
  );
  schedule_diagnostics.def_prop_ro(
      "is_stage_1_feasible", &evaluation::ScheduleDiagnostics::is_stage_1_feasible
  );
  bind_result_serialization(
      schedule_diagnostics, "ScheduleDiagnostics", &schedule_diagnostics_fields
  );

  module.def(
      "diagnose_schedule",
      [](const ProblemData& problem,
         const Schedule& schedule,
         evaluation::Params evaluation_params) -> evaluation::ScheduleDiagnostics {
        return evaluation::diagnose_schedule(problem, schedule, evaluation_params);
      },
      "problem"_a,
      "schedule"_a,
      "evaluation_params"_a = evaluation::Params{},
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "evaluate_schedule",
      [](const ProblemData& problem, const Schedule& schedule, evaluation::Params evaluation_params)
          -> double { return evaluation::evaluate_schedule(problem, schedule, evaluation_params); },
      "problem"_a,
      "schedule"_a,
      "evaluation_params"_a = evaluation::Params{},
      nb::call_guard<nb::gil_scoped_release>()
  );
}

}  // namespace cetp::bindings
