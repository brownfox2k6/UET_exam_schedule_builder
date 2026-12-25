#pragma once

#include <cstdint>
#include <ranges>
#include <string>

#include "domain/exam.hpp"
#include "domain/room.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "utils/csr_matrix.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/vector.hpp"

namespace cetp {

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
  Vector<uint8_t> section_single_room;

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
  ~ProblemData() = default;
  ProblemData(const ProblemData&) = delete;
  auto operator=(const ProblemData&) -> ProblemData& = delete;
  ProblemData(ProblemData&&) noexcept = default;
  auto operator=(ProblemData&&) noexcept -> ProblemData& = default;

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

}  // namespace cetp
