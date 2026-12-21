#pragma once

#include <algorithm>
#include <cstdint>
#include <ranges>
#include <string>

#include "domain/exam.hpp"
#include "domain/room.hpp"
#include "domain/types.hpp"
#include "utils/csr_matrix.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp {

/** Aggregate minimum-seat and minimum-room demand or usage for one slot and room pool. */
struct SlotLoad {
  // NOLINTBEGIN(*-non-private-*)
  int students = 0;
  int min_rooms = 0;
  // NOLINTEND(*-non-private-*)

  constexpr auto operator+=(SlotLoad other) noexcept -> SlotLoad& {
    students += other.students;
    min_rooms += other.min_rooms;
    return *this;
  }

  constexpr auto operator-=(SlotLoad other) noexcept -> SlotLoad& {
    students -= other.students;
    min_rooms -= other.min_rooms;
    return *this;
  }

  [[nodiscard]] friend constexpr auto operator-(SlotLoad load) noexcept -> SlotLoad {
    return {.students = -load.students, .min_rooms = -load.min_rooms};
  }

  [[nodiscard]] friend constexpr auto operator+(SlotLoad lhs, SlotLoad rhs) noexcept -> SlotLoad {
    lhs += rhs;
    return lhs;
  }

  [[nodiscard]] friend constexpr auto operator-(SlotLoad lhs, SlotLoad rhs) noexcept -> SlotLoad {
    lhs -= rhs;
    return lhs;
  }

  friend constexpr auto operator==(SlotLoad, SlotLoad) -> bool = default;
};

/** Stage-1 upper bound for a room pool (pool 0 represents all rooms globally). */
struct CapacityLimit {
  // NOLINTBEGIN(*-non-private-*)
  int64_t seats = 0;
  int rooms = 0;
  // NOLINTEND(*-non-private-*)

  [[nodiscard]] constexpr auto accepts(SlotLoad load) const noexcept -> bool {
    return int64_t(load.students) <= seats && load.min_rooms <= rooms;
  }
};

/** Demand placed by an exam on one room pool (`pool == GLOBAL_POOL` is the global pool). */
struct PoolDemand {
  PoolId pool = GLOBAL_POOL;
  SlotLoad load;
};

/**
 * Stores the immutable, preprocessed data of an exam timetabling problem.
 *
 * Uses a Structure-of-Arrays (SoA) layout for cache locality during repeated evaluation and
 * construction of solutions. All matrices and arrays are built once during initialization and
 * treated as read-only afterward, making `ProblemData` safe to share across threads.
 */
struct ProblemData {
  // NOLINTBEGIN(*-non-private-member-*)
  // --- Problem dimensions ---
  int num_exams = 0;
  int num_slots = 0;
  int num_rooms = 0;
  int num_campuses = 0;
  int num_room_pools = 0;
  int num_sections = 0;
  int num_students = 0;
  int num_enrollments = 0;
  int64_t total_room_capacity = 0;

  // --- Student ID string <-> int mapping ---
  Vector<std::string> student_codes;

  // --- Section <-> Exam mapping ---

  // `exam_section_offsets[i]` tells the first section index of exam `i`.
  // It has size `num_exams + 1` with `exam_section_offsets[num_exams] = num_sections`
  Vector<int> exam_section_offsets;
  Vector<ExamId> section_to_exam;

  // --- Exams metadata ---
  Vector<std::string> exam_codes;
  Vector<int> exam_credits;
  Vector<int> exam_student_counts;

  // --- Sections metadata ---
  Vector<std::string> section_codes;
  Vector<int> section_student_counts;
  Vector<bool> section_single_room;

  // --- Time slots metadata ---
  Vector<Timestamp> slot_timestamps;

  // --- Rooms metadata ---
  Vector<std::string> room_codes;
  Vector<int> room_capacities;
  Vector<std::string> campus_names;
  Vector<CampusId> room_campus_ids;

  // --- Stage-1 capacity pools (pool 0 = global, pools 1+ = restricted room subsets) ---
  Vector<CapacityLimit> pool_limits;
  Vector<int> section_min_rooms;
  JaggedArray<PoolDemand> exam_pool_demands;

  // --- Conflict graph ---

  /**
   * CSR matrix representation of pairwise student conflicts.
   * Accessing row `i` returns a `CsrRowView<int>` providing:
   * - `indices`: IDs of exams `j` sharing at least one student with exam `i`.
   * - `values`: exact shared student counts between exam `i` and exam `j`.
   */
  CsrMatrix<int> conflicts_csr;

  /**
   * Weighted conflict degree for each exam: sum of shared student counts between exam `i` and
   * every conflicting exam `j`, used to prioritize exams.
   */
  Vector<int> weighted_conflict_degrees;

  // --- Initial exam feasibility constraints ---

  // `feasible_slots_by_exam[i]` contains slot IDs eligible for exam `i`.
  JaggedArray<SlotId> feasible_slots_by_exam;

  // `feasible_rooms_by_section[i]` contains room IDs eligible for section `i`.
  JaggedArray<RoomId> feasible_rooms_by_section;

  // NOLINTEND(*-non-private-member-*)

  ProblemData(const Vector<Exam>& exams, const Vector<Room>& rooms);

  [[nodiscard]] auto exams() const noexcept -> std::ranges::iota_view<ExamId, ExamId> {
    return std::views::iota(0, num_exams);
  }
  [[nodiscard]] auto sections() const noexcept -> std::ranges::iota_view<SectionId, SectionId> {
    return std::views::iota(0, num_sections);
  }
  [[nodiscard]] auto students() const noexcept -> std::ranges::iota_view<StudentId, StudentId> {
    return std::views::iota(0, num_students);
  }
  [[nodiscard]] auto slots() const noexcept -> std::ranges::iota_view<SlotId, SlotId> {
    return std::views::iota(0, num_slots);
  }
  [[nodiscard]] auto room_pools() const noexcept -> std::ranges::iota_view<PoolId, PoolId> {
    return std::views::iota(0, num_room_pools);
  }

  /** Returns true if `exam_1` and `exam_2` share at least one enrolled student. */
  [[nodiscard]] auto has_conflict(ExamId exam_1, ExamId exam_2) const noexcept -> bool {
    return conflict_adjacency_[exam_1, exam_2] != 0;
  }

  // Returns section indices belonging to the given `exam`.
  [[nodiscard]] auto sections_of_exam(ExamId exam) const noexcept
      -> std::ranges::iota_view<SectionId, SectionId>;

private:
  Matrix<uint8_t> conflict_adjacency_;
};  // struct ProblemData

/**
 * Visits each room pool touched by swapping `exam_1` and `exam_2`, passing the pool index and net
 * load delta applied to `exam_1`'s slot (`incoming - outgoing`). Stops early if `callback` returns
 * `false`.
 */
template <typename Callback>
auto for_each_swap_pool_delta(
    const ProblemData& problem,
    ExamId exam_1,
    ExamId exam_2,
    Callback callback
) -> bool {
  const Span<const PoolDemand> demands_1 = problem.exam_pool_demands[exam_1];
  const Span<const PoolDemand> demands_2 = problem.exam_pool_demands[exam_2];
  int index_1 = 0;
  int index_2 = 0;

  while (index_1 < demands_1.size() || index_2 < demands_2.size()) {
    const PoolId pool_1 =
        index_1 < demands_1.size() ? demands_1[index_1].pool : problem.num_room_pools;
    const PoolId pool_2 =
        index_2 < demands_2.size() ? demands_2[index_2].pool : problem.num_room_pools;
    const PoolId pool = std::min(pool_1, pool_2);
    const SlotLoad outgoing_load = pool_1 == pool ? demands_1[index_1++].load : SlotLoad{};
    const SlotLoad incoming_load = pool_2 == pool ? demands_2[index_2++].load : SlotLoad{};
    if (incoming_load == outgoing_load) {
      continue;
    }
    if (!callback(pool, incoming_load - outgoing_load)) {
      return false;
    }
  }
  return true;
}

}  // namespace cetp
