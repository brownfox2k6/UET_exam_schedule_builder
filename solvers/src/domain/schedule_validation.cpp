#include "domain/schedule_validation.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <format>
#include <string>

#include "domain/problem_data.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "utils/enumerate.hpp"
#include "utils/exception.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"

namespace cetp {
namespace {

enum class FeasibilityCheckMode : int8_t { ThrowOnFirst, CollectAll };

void validate_schedule_length(const ProblemData& problem, ScheduleView schedule) {
  if (schedule.size() != problem.exams.count()) {
    throw invalid_argument(
        "Schedule length ({}) must match the number of exams ({})",
        schedule.size(),
        problem.exams.count()
    );
  }
}

void check_slot_and_conflict_rules(
    const ProblemData& problem,
    ScheduleView schedule,
    FeasibilityCheckMode mode,
    Stage1FeasibilityReport& report
) {
  for (ExamId exam : problem.exams.ids()) {
    const SlotId slot = schedule[exam];
    if (!std::ranges::binary_search(problem.exams.eligible_slots[exam], slot)) {
      if (mode == FeasibilityCheckMode::ThrowOnFirst) {
        throw invalid_argument(
            "Exam '{}' assigned to ineligible slot {}", problem.exams.codes[exam], slot
        );
      }
      ++report.ineligible_slot_assignments;
    }

    const Span<const ExamId> conflict_exams = problem.conflicts.neighbors(exam);
    const Span<const int> shared_counts = problem.conflicts.shared_students(exam);
    for (const auto [neighbor_index, neighbor_exam] : enumerate(conflict_exams)) {
      if (neighbor_exam > exam && slot == schedule[neighbor_exam]) {
        if (mode == FeasibilityCheckMode::ThrowOnFirst) {
          throw invalid_argument(
              "Exams '{}' and '{}' conflict in slot {}",
              problem.exams.codes[exam],
              problem.exams.codes[neighbor_exam],
              slot
          );
        }
        report.weighted_student_conflicts += shared_counts[neighbor_index];
        ++report.conflicting_exam_pairs;
      }
    }
  }
}

auto build_slot_loads(const ProblemData& problem, ScheduleView schedule) -> Matrix<SlotLoad> {
  Matrix<SlotLoad> slot_loads(problem.slots.count(), problem.room_pools.count(), SlotLoad{});
  for (ExamId exam : problem.exams.ids()) {
    const SlotId slot = schedule[exam];
    for (const PoolDemand& demand : problem.exams.pool_demands[exam]) {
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
  for (SlotId slot : problem.slots.ids()) {
    for (PoolId pool : problem.room_pools.ids()) {
      const SlotLoad load = report.slot_loads[slot, pool];
      const CapacityLimit limit = problem.room_pools.limits[pool];
      if (limit.accepts(load)) {
        continue;
      }
      if (mode == FeasibilityCheckMode::CollectAll) {
        ++report.pool_violations;
        continue;
      }
      if (load.min_seats > limit.seats) {
        const std::string target =
            (pool == GLOBAL_POOL ? "exceeds total room capacity"
                                 : std::format("exceeds room pool {} capacity", pool));
        throw invalid_argument(
            "Slot {} {} ({} min seats > {} seats)", slot, target, load.min_seats, limit.seats
        );
      }
      assert(load.min_rooms > limit.rooms);
      const std::string target =
          (pool == GLOBAL_POOL ? "requires more rooms than available"
                               : std::format("exceeds room pool {} room count", pool));
      throw invalid_argument(
          "Slot {} {} ({} min rooms > {} rooms)", slot, target, load.min_rooms, limit.rooms
      );
    }
  }
}

auto run_stage_1_feasibility_checks(
    const ProblemData& problem,
    ScheduleView schedule,
    FeasibilityCheckMode mode
) -> Stage1FeasibilityReport {
  validate_schedule_bounds(problem, schedule);
  Stage1FeasibilityReport report;
  check_slot_and_conflict_rules(problem, schedule, mode, report);
  check_pool_capacity_rules(problem, schedule, mode, report);
  return report;
}

}  // namespace

void validate_schedule_bounds(const ProblemData& problem, ScheduleView schedule) {
  validate_schedule_length(problem, schedule);
  for (ExamId exam : problem.exams.ids()) {
    if (const SlotId slot = schedule[exam]; slot < 0 || slot >= problem.slots.count()) {
      throw invalid_argument(
          "Exam '{}' assigned to out-of-range slot {}", problem.exams.codes[exam], slot
      );
    }
  }
}

void validate_slot_and_conflict_rules(const ProblemData& problem, ScheduleView schedule) {
  validate_schedule_bounds(problem, schedule);
  Stage1FeasibilityReport report;
  check_slot_and_conflict_rules(problem, schedule, FeasibilityCheckMode::ThrowOnFirst, report);
}

auto validate_and_build_slot_loads(const ProblemData& problem, ScheduleView schedule)
    -> Matrix<SlotLoad> {
  return run_stage_1_feasibility_checks(problem, schedule, FeasibilityCheckMode::ThrowOnFirst)
      .slot_loads;
}

auto check_stage_1_feasibility(const ProblemData& problem, ScheduleView schedule)
    -> Stage1FeasibilityReport {
  return run_stage_1_feasibility_checks(problem, schedule, FeasibilityCheckMode::CollectAll);
}

}  // namespace cetp
