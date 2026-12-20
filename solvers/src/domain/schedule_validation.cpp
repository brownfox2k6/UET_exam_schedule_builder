#include "domain/schedule_validation.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

#include "domain/problem_data.hpp"
#include "domain/types.hpp"
#include "utils/exception.hpp"
#include "utils/matrix.hpp"

namespace cetp {
namespace {

enum class FeasibilityCheckMode : std::int8_t { ThrowOnFirst, CollectAll };

void validate_schedule_length(const ProblemData& problem, ScheduleView schedule) {
  if (schedule.size() != problem.num_exams) {
    throw invalid_argument(
        "Schedule length ({}) must match the number of exams ({})",
        schedule.size(),
        problem.num_exams
    );
  }
}

void validate_structural_schedule(
    const ProblemData& problem,
    ScheduleView schedule,
    FeasibilityCheckMode mode
) {
  if (mode == FeasibilityCheckMode::CollectAll) {
    validate_schedule_bounds(problem, schedule);
  } else {
    validate_schedule_length(problem, schedule);
  }
}

void check_slot_and_conflict_rules(
    const ProblemData& problem,
    ScheduleView schedule,
    FeasibilityCheckMode mode,
    Stage1FeasibilityReport& report
) {
  for (ExamId exam : problem.exams()) {
    const SlotId slot = schedule[exam];
    if (!std::ranges::binary_search(problem.feasible_slots_by_exam[exam], slot)) {
      if (mode == FeasibilityCheckMode::ThrowOnFirst) {
        throw invalid_argument(
            "Exam '{}' assigned to invalid or infeasible slot {}", problem.exam_codes[exam], slot
        );
      }
      ++report.infeasible_slot_assignments;
    }

    const auto [conflict_exams, shared_counts] = problem.conflicts_csr[exam];
    for (int neighbor_index = 0; neighbor_index < conflict_exams.size(); ++neighbor_index) {
      const ExamId other = conflict_exams[neighbor_index];
      if (other > exam && slot == schedule[other]) {
        if (mode == FeasibilityCheckMode::ThrowOnFirst) {
          throw invalid_argument(
              "Exams '{}' and '{}' conflict in slot {}",
              problem.exam_codes[exam],
              problem.exam_codes[other],
              slot
          );
        }
        report.student_conflicts += shared_counts[neighbor_index];
        ++report.student_conflict_pairs;
      }
    }
  }
}

auto build_slot_loads(const ProblemData& problem, ScheduleView schedule) -> Matrix<SlotLoad> {
  Matrix<SlotLoad> slot_loads(problem.num_slots, problem.num_room_pools, SlotLoad{});
  for (ExamId exam : problem.exams()) {
    const SlotId slot = schedule[exam];
    if (slot == UNASSIGNED_SLOT) {
      continue;
    }
    for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
      slot_loads[slot, demand.pool] += demand.load;
    }
  }
  return slot_loads;
}

void check_pool_capacity_rules(
    const ProblemData& problem,
    ScheduleView schedule,
    FeasibilityCheckMode mode,
    Stage1FeasibilityReport& report
) {
  report.slot_loads = build_slot_loads(problem, schedule);
  for (SlotId slot : problem.slots()) {
    for (PoolId pool : problem.room_pools()) {
      const SlotLoad load = report.slot_loads[slot, pool];
      const CapacityLimit limit = problem.pool_limits[pool];
      if (limit.accepts(load)) {
        continue;
      }
      if (mode == FeasibilityCheckMode::CollectAll) {
        ++report.pool_violations;
        continue;
      }
      if (load.students > limit.seats) {
        const std::string target =
            (pool == GLOBAL_POOL ? "exceeds total room capacity"
                                 : std::format("exceeds room pool {} capacity", pool));
        throw invalid_argument(
            "Slot {} {} ({} students > {} seats)", slot, target, load.students, limit.seats
        );
      }
      if (load.min_rooms > limit.rooms) {
        const std::string target =
            (pool == GLOBAL_POOL ? "requires more rooms than available"
                                 : std::format("exceeds room pool {} room count", pool));
        throw invalid_argument(
            "Slot {} {} ({} min rooms > {} rooms)", slot, target, load.min_rooms, limit.rooms
        );
      }
    }
  }
}

auto run_stage_1_feasibility_checks(
    const ProblemData& problem,
    ScheduleView schedule,
    FeasibilityCheckMode mode
) -> Stage1FeasibilityReport {
  validate_structural_schedule(problem, schedule, mode);
  Stage1FeasibilityReport report;
  check_slot_and_conflict_rules(problem, schedule, mode, report);
  check_pool_capacity_rules(problem, schedule, mode, report);
  return report;
}

}  // namespace

void validate_schedule_bounds(const ProblemData& problem, ScheduleView schedule) {
  validate_schedule_length(problem, schedule);
  for (ExamId exam : problem.exams()) {
    const SlotId slot = schedule[exam];
    if (slot < 0 || slot >= problem.num_slots) {
      throw invalid_argument(
          "Exam '{}' assigned to out-of-range slot {}", problem.exam_codes[exam], slot
      );
    }
  }
}

void validate_slot_conflicts(const ProblemData& problem, const Schedule& schedule) {
  validate_structural_schedule(problem, schedule, FeasibilityCheckMode::ThrowOnFirst);
  Stage1FeasibilityReport report;
  check_slot_and_conflict_rules(problem, schedule, FeasibilityCheckMode::ThrowOnFirst, report);
}

auto validate_schedule_and_compute_loads(const ProblemData& problem, ScheduleView schedule)
    -> Matrix<SlotLoad> {
  return run_stage_1_feasibility_checks(problem, schedule, FeasibilityCheckMode::ThrowOnFirst)
      .slot_loads;
}

void validate_schedule(const ProblemData& problem, const Schedule& schedule) {
  run_stage_1_feasibility_checks(problem, schedule, FeasibilityCheckMode::ThrowOnFirst);
}

auto check_stage_1_feasibility(const ProblemData& problem, ScheduleView schedule)
    -> Stage1FeasibilityReport {
  return run_stage_1_feasibility_checks(problem, schedule, FeasibilityCheckMode::CollectAll);
}

}  // namespace cetp
