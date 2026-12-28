#include <cstdint>
#include <utility>

#include <nanobind/nanobind.h>

#include "bindings/common.hpp"
#include "bindings/register.hpp"
#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "rooms/params.hpp"
#include "rooms/room_allocator.hpp"
#include "rooms/room_assignment.hpp"
#include "rooms/room_diagnostics.hpp"
#include "utils/exception.hpp"
#include "utils/jagged_array.hpp"
#include "utils/random.hpp"
#include "utils/vector.hpp"

namespace cetp::bindings {
namespace {

using nb::literals::operator""_a;

auto status_name(rooms::RoomAssignmentStatus status) noexcept -> const char* {
  switch (status) {
    using enum rooms::RoomAssignmentStatus;
  case OPTIMAL:
    return "OPTIMAL";
  case FEASIBLE:
    return "FEASIBLE";
  case UNKNOWN:
    return "UNKNOWN";
  case INFEASIBLE:
    return "INFEASIBLE";
  }
  std::unreachable();
}

auto room_assignment_fields(const rooms::RoomAssignment& self, bool json_safe) -> nb::dict {
  nb::dict fields;
  fields["is_found"] = self.is_found();
  fields["status"] = json_safe ? nb::cast(status_name(self.status)) : nb::cast(self.status);
  fields["room_count"] = self.room_count();
  fields["extra_campuses"] = self.extra_campuses;
  fields["unused_capacity"] = self.unused_capacity;
  fields["elapsed_seconds"] = to_python_double(self.elapsed_seconds, json_safe);
  fields["non_empty_slot_count"] = self.non_empty_slot_count;
  fields["optimal_slot_count"] = self.optimal_slot_count;
  fields["suboptimal_slot_count"] = self.suboptimal_slot_count;
  fields["max_slot_elapsed_seconds"] = to_python_double(self.max_slot_elapsed_seconds, json_safe);
  fields["total_objective_gap"] = to_python_double(self.total_objective_gap, json_safe);
  fields["max_slot_relative_gap"] = to_python_double(self.max_slot_relative_gap, json_safe);
  if (json_safe) {
    nb::list rooms_by_section;
    for (SectionId section_id = 0; section_id < self.rooms_by_section.num_rows(); ++section_id) {
      rooms_by_section.append(nb::cast(self.rooms_by_section[section_id]));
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
  fields["extra_campuses"] = self.extra_campuses;
  fields["unused_capacity"] = self.unused_capacity;
  fields["shared_room_conflicts"] = self.shared_room_conflicts;
  fields["unassigned_sections"] = self.unassigned_sections;
  fields["duplicate_room_assignments"] = self.duplicate_room_assignments;
  fields["ineligible_room_assignments"] = self.ineligible_room_assignments;
  fields["multi_campus_sections"] = self.multi_campus_sections;
  fields["capacity_violations"] = self.capacity_violations;
  fields["room_count_violations"] = self.room_count_violations;
  fields["is_stage_2_feasible"] = self.is_stage_2_feasible();
  return fields;
}

}  // namespace

void bind_rooms(nb::module_& module) {
  using Params = rooms::Params;
  const Params defaults;
  auto params_class =
      bind_params_class<Params>(module, "RoomAssignmentParams", [](const Params& self) -> nb::dict {
        nb::dict result;
        result["slot_time_limit"] = self.slot_time_limit();
        result["num_workers"] = self.num_workers();
        return result;
      });
  params_class.def(
      nb::new_([](double slot_time_limit, int num_workers) -> Params {
        Params params;
        params.set_slot_time_limit(slot_time_limit);
        params.set_num_workers(num_workers);
        return params;
      }),
      "slot_time_limit"_a = defaults.slot_time_limit(),
      "num_workers"_a = defaults.num_workers()
  );
  params_class.def_prop_rw(
      "slot_time_limit", &Params::slot_time_limit, &Params::set_slot_time_limit
  );
  params_class.def_prop_rw("num_workers", &Params::num_workers, &Params::set_num_workers);

  auto status = nb::enum_<rooms::RoomAssignmentStatus>(module, "RoomAssignmentStatus");
  status.value("OPTIMAL", rooms::RoomAssignmentStatus::OPTIMAL);
  status.value("FEASIBLE", rooms::RoomAssignmentStatus::FEASIBLE);
  status.value("UNKNOWN", rooms::RoomAssignmentStatus::UNKNOWN);
  status.value("INFEASIBLE", rooms::RoomAssignmentStatus::INFEASIBLE);

  auto room_assignment_class = nb::class_<rooms::RoomAssignment>(module, "RoomAssignment");
  room_assignment_class.def_prop_ro("is_found", &rooms::RoomAssignment::is_found);
  room_assignment_class.def_ro("status", &rooms::RoomAssignment::status);
  room_assignment_class.def_prop_ro("room_count", &rooms::RoomAssignment::room_count);
  room_assignment_class.def_ro("extra_campuses", &rooms::RoomAssignment::extra_campuses);
  room_assignment_class.def_ro("unused_capacity", &rooms::RoomAssignment::unused_capacity);
  room_assignment_class.def_ro("elapsed_seconds", &rooms::RoomAssignment::elapsed_seconds);
  room_assignment_class.def_ro(
      "non_empty_slot_count", &rooms::RoomAssignment::non_empty_slot_count
  );
  room_assignment_class.def_ro("optimal_slot_count", &rooms::RoomAssignment::optimal_slot_count);
  room_assignment_class.def_ro(
      "suboptimal_slot_count", &rooms::RoomAssignment::suboptimal_slot_count
  );
  room_assignment_class.def_ro(
      "max_slot_elapsed_seconds", &rooms::RoomAssignment::max_slot_elapsed_seconds
  );
  room_assignment_class.def_ro("total_objective_gap", &rooms::RoomAssignment::total_objective_gap);
  room_assignment_class.def_ro(
      "max_slot_relative_gap", &rooms::RoomAssignment::max_slot_relative_gap
  );
  room_assignment_class.def(
      "rooms_for_section", &rooms::RoomAssignment::rooms_for_section, "section_id"_a
  );
  bind_result_serialization(room_assignment_class, "RoomAssignment", &room_assignment_fields);

  auto room_diagnostics =
      nb::class_<rooms::RoomAssignmentDiagnostics>(module, "RoomAssignmentDiagnostics");
  room_diagnostics.def_ro("room_count", &rooms::RoomAssignmentDiagnostics::room_count);
  room_diagnostics.def_ro("extra_campuses", &rooms::RoomAssignmentDiagnostics::extra_campuses);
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
      "ineligible_room_assignments", &rooms::RoomAssignmentDiagnostics::ineligible_room_assignments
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
      "is_stage_2_feasible", &rooms::RoomAssignmentDiagnostics::is_stage_2_feasible
  );
  bind_result_serialization(
      room_diagnostics, "RoomAssignmentDiagnostics", &room_assignment_diagnostics_fields
  );

  module.def(
      "assign_rooms",
      [](const ProblemData& problem,
         const Schedule& schedule,
         rooms::Params room_assignment_params,
         uint64_t base_seed) -> rooms::RoomAssignment {
        return rooms::assign_rooms(problem, schedule, room_assignment_params, base_seed);
      },
      "problem"_a,
      "schedule"_a,
      "room_assignment_params"_a = rooms::Params{},
      nb::kw_only(),
      "base_seed"_a = DEFAULT_BASE_SEED,
      nb::call_guard<nb::gil_scoped_release>()
  );

  module.def(
      "diagnose_room_assignment",
      [](const ProblemData& problem,
         const Schedule& schedule,
         const Vector<Vector<RoomId>>& rooms_by_section) -> rooms::RoomAssignmentDiagnostics {
        JaggedArray<RoomId> flattened;
        flattened.reserve_num_rows(rooms_by_section.size());
        int total_elements = 0;
        for (const Vector<RoomId>& row : rooms_by_section) {
          total_elements += row.size();
        }
        flattened.reserve_num_elements(total_elements);
        for (const Vector<RoomId>& row : rooms_by_section) {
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
      [](const ProblemData& problem,
         const Schedule& schedule,
         const rooms::RoomAssignment& room_assignment) -> rooms::RoomAssignmentDiagnostics {
        if (!room_assignment.is_found()) {
          throw invalid_argument("Cannot diagnose rooms from an unfound RoomAssignment");
        }
        return rooms::diagnose_room_assignment(problem, schedule, room_assignment.rooms_by_section);
      },
      "problem"_a,
      "schedule"_a,
      "room_assignment"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );
}

}  // namespace cetp::bindings
