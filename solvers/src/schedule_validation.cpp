#include "schedule_validation.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "problem_data.hpp"
#include "utils/matrix.hpp"
#include "utils/vector.hpp"

namespace cetp {

void validate_slot_conflicts(const ProblemData& problem, const Vector<int>& schedule) {
  if (schedule.size() != problem.num_exams) {
    throw std::invalid_argument(
        std::format(
            "Schedule length ({}) must match the number of exams ({})",
            schedule.size(),
            problem.num_exams
        )
    );
  }

  for (int exam : problem.exams()) {
    const int slot = schedule[exam];
    const auto feasible = problem.feasible_slots_by_exam[exam];
    // NOLINTNEXTLINE(modernize-use-ranges) -- clangd strict-includes flags std::ranges::binary_search on Apple libc++.
    if (!std::binary_search(feasible.begin(), feasible.end(), slot)) {
      throw std::invalid_argument(
          std::format(
              "Exam '{}' assigned to invalid or infeasible slot {}",
              problem.exam_codes[exam],
              slot
          )
      );
    }

    for (int other : problem.conflicts_csr[exam].indices) {
      if (other > exam && slot == schedule[other]) {
        throw std::invalid_argument(
            std::format(
                "Exams '{}' and '{}' conflict in slot {}",
                problem.exam_codes[exam],
                problem.exam_codes[other],
                slot
            )
        );
      }
    }
  }
}

void validate_schedule(const ProblemData& problem, const Vector<int>& schedule) {
  validate_slot_conflicts(problem, schedule);

  Matrix<SlotLoad> slot_loads(problem.num_slots, problem.num_room_pools, SlotLoad{});

  for (int exam : problem.exams()) {
    const int slot = schedule[exam];
    for (const PoolDemand& demand : problem.exam_pool_demands[exam]) {
      const int pool = demand.pool;
      SlotLoad& load = slot_loads[slot, pool];
      load += demand.load;
      const CapacityLimit limit = problem.pool_limits[pool];
      if (limit.accepts(load)) {
        continue;
      }

      if (load.students > limit.seats) {
        if (pool == 0) {
          throw std::invalid_argument(
              std::format(
                  "Slot {} exceeds total room capacity ({} students > {} seats)",
                  slot,
                  load.students,
                  limit.seats
              )
          );
        }
        throw std::invalid_argument(
            std::format(
                "Slot {} exceeds room pool {} capacity ({} students > {} seats)",
                slot,
                pool,
                load.students,
                limit.seats
            )
        );
      }
      if (load.min_rooms > limit.rooms) {
        if (pool == 0) {
          throw std::invalid_argument(
              std::format(
                  "Slot {} requires more rooms than available ({} min rooms > {} rooms)",
                  slot,
                  load.min_rooms,
                  limit.rooms
              )
          );
        }
        throw std::invalid_argument(
            std::format(
                "Slot {} exceeds room pool {} room count ({} min rooms > {} rooms)",
                slot,
                pool,
                load.min_rooms,
                limit.rooms
            )
        );
      }
    }
  }
}

}  // namespace cetp
