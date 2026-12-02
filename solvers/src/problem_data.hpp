#pragma once

#include <cstdint>
#include <ranges>
#include <string>

#include "exam.hpp"
#include "room.hpp"
#include "utils/csr_matrix.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/vector.hpp"

namespace cetp {

/** Aggregate student and minimum-room demand or usage for one slot and room pool. */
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

/** Demand placed by an exam on one room pool (`pool == 0` is always the global pool). */
struct PoolDemand {
  // NOLINTBEGIN(*-non-private-*)
  int pool = 0;
  SlotLoad load;
  // NOLINTEND(*-non-private-*)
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
  int num_locations = 0;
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
  Vector<int> section_to_exam;

  // --- Exams metadata ---
  Vector<std::string> exam_codes;
  Vector<int> exam_credits;
  Vector<int> exam_student_counts;

  // --- Sections metadata ---
  Vector<std::string> section_codes;
  Vector<int> section_student_counts;

  // --- Time slots metadata ---
  Vector<int64_t> slot_timestamps;

  // --- Rooms metadata ---
  Vector<std::string> room_codes;
  Vector<int> room_capacities;
  Vector<std::string> location_names;
  Vector<int> room_location_ids;

  // --- Stage-1 capacity pools (pool 0 = global, pools 1+ = restricted room subsets) ---
  Vector<CapacityLimit> pool_limits;
  Vector<int> section_min_rooms;
  JaggedArray<PoolDemand> exam_pool_demands;

  // --- Conflict graph ---

  // `conflicts_matrix(i, j)` tells the number of students taking both exams `i` and `j`
  Matrix<int> conflicts_matrix;

  /**
   * CSR matrix representation of `conflicts_matrix`.
   * Accessing row `i` returns a `CsrRowView<int>` providing:
   * - `indices`: IDs of exams `j` sharing at least one student with exam `i`.
   * - `values`: exact shared student counts between exam `i` and exam `j`.
   */
  CsrMatrix<int> conflicts_csr;

  /**
   * Weighted conflict degree for each exam: sum of shared student counts between exam `i` and
   * every conflicting exam `j` (row sum of `conflicts_matrix`), used to prioritize exams.
   */
  Vector<int> weighted_conflict_degrees;

  // --- Initial exam feasibility constraints ---

  // `feasible_slots_by_exam[i]` contains slots IDs eligible for exam `i`
  JaggedArray<int> feasible_slots_by_exam;

  // `feasible_rooms_by_section[i]` contains room IDs eligible for section `i`.
  JaggedArray<int> feasible_rooms_by_section;

  // NOLINTEND(*-non-private-member-*)

  ProblemData(const Vector<Exam>& exams, const Vector<Room>& rooms);

  [[nodiscard]] auto exams() const noexcept -> std::ranges::iota_view<int, int> {
    return std::views::iota(0, num_exams);
  }
  [[nodiscard]] auto sections() const noexcept -> std::ranges::iota_view<int, int> {
    return std::views::iota(0, num_sections);
  }
  [[nodiscard]] auto students() const noexcept -> std::ranges::iota_view<int, int> {
    return std::views::iota(0, num_students);
  }
  [[nodiscard]] auto slots() const noexcept -> std::ranges::iota_view<int, int> {
    return std::views::iota(0, num_slots);
  }
  [[nodiscard]] auto rooms() const noexcept -> std::ranges::iota_view<int, int> {
    return std::views::iota(0, num_rooms);
  }

  // Returns section indices belonging to the given `exam`
  [[nodiscard]] auto sections_of_exam(int exam) const noexcept -> std::ranges::iota_view<int, int>;
};  // struct ProblemData

}  // namespace cetp
