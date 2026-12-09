#include "schedule_validation.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>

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
    if (!std::ranges::binary_search(feasible, slot)) {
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
        const std::string target = pool == 0 ? "exceeds total room capacity"
                                             : std::format("exceeds room pool {} capacity", pool);
        throw std::invalid_argument(
            std::format(
                "Slot {} {} ({} students > {} seats)",
                slot,
                target,
                load.students,
                limit.seats
            )
        );
      }
      if (load.min_rooms > limit.rooms) {
        const std::string target = pool == 0 ? "requires more rooms than available"
                                             : std::format("exceeds room pool {} room count", pool);
        throw std::invalid_argument(
            std::format(
                "Slot {} {} ({} min rooms > {} rooms)",
                slot,
                target,
                load.min_rooms,
                limit.rooms
            )
        );
      }
    }
  }
}

}  // namespace cetp
