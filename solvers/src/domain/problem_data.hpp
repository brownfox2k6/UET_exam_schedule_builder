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
#include "utils/span.hpp"
#include "utils/vector.hpp"

namespace cetp {

/**
 * Immutable, preprocessed SoA representation of a CETP instance, grouped by domain entity.
 *
 * Each nested struct holds parallel arrays indexed by its entity ID (`0..count()-1`). Built once
 * during initialization and treated as read-only afterward so it can be shared across threads.
 */
class ProblemData {
  class Builder;

public:
  /** Per-exam metadata, feasibility lists, pool demands, and section-slice offsets. */
  class Exams {
  public:
    Vector<std::string> codes;
    Vector<int> credits;
    Vector<int> student_counts;
    JaggedArray<SlotId> feasible_slots;
    JaggedArray<PoolDemand> pool_demands;

    [[nodiscard]] auto count() const noexcept -> int { return codes.size(); }
    [[nodiscard]] auto ids() const noexcept -> std::ranges::iota_view<ExamId, ExamId> {
      return std::views::iota(0, count());
    }
    [[nodiscard]] auto sections_of(ExamId exam) const noexcept
        -> std::ranges::iota_view<SectionId, SectionId> {
      return std::views::iota(section_offsets_[exam], section_offsets_[exam + 1]);
    }

  private:
    friend class Builder;

    // `section_offsets_[i]` is the first section index of exam `i` (size = `count() + 1`).
    Vector<int> section_offsets_;
  };

  /** Per-section metadata, owning exam IDs, Stage-2 bounds, and eligible room lists. */
  struct Sections {
    Vector<std::string> codes;
    Vector<ExamId> exam_ids;
    Vector<int> student_counts;
    Vector<uint8_t> is_single_room;
    Vector<int> min_rooms;
    JaggedArray<RoomId> feasible_rooms;

    [[nodiscard]] auto count() const noexcept -> int { return codes.size(); }
    [[nodiscard]] auto ids() const noexcept -> std::ranges::iota_view<SectionId, SectionId> {
      return std::views::iota(0, count());
    }
  };

  /** Per-room metadata, campus indices, and total seat capacity across all rooms. */
  struct Rooms {
    Vector<std::string> codes;
    Vector<int> capacities;
    Vector<CampusId> campus_ids;
    int64_t total_capacity = 0;

    [[nodiscard]] auto count() const noexcept -> int { return codes.size(); }
    [[nodiscard]] auto ids() const noexcept -> std::ranges::iota_view<RoomId, RoomId> {
      return std::views::iota(0, count());
    }
  };

  /** Deduplicated campus names indexed by `CampusId`. */
  struct Campuses {
    Vector<std::string> names;

    [[nodiscard]] auto count() const noexcept -> int { return names.size(); }
    [[nodiscard]] auto ids() const noexcept -> std::ranges::iota_view<CampusId, CampusId> {
      return std::views::iota(0, count());
    }
  };

  /** Sorted unique time slot timestamps indexed by `SlotId`. */
  struct Slots {
    Vector<Timestamp> timestamps;

    [[nodiscard]] auto count() const noexcept -> int { return timestamps.size(); }
    [[nodiscard]] auto ids() const noexcept -> std::ranges::iota_view<SlotId, SlotId> {
      return std::views::iota(0, count());
    }
  };

  /** Deduplicated student codes indexed by `StudentId` and total enrollment count. */
  struct Students {
    Vector<std::string> codes;
    int total_enrollments = 0;

    [[nodiscard]] auto count() const noexcept -> int { return codes.size(); }
    [[nodiscard]] auto ids() const noexcept -> std::ranges::iota_view<StudentId, StudentId> {
      return std::views::iota(0, count());
    }
  };

  /** Stage-1 capacity pools (pool 0 = global, pools 1+ = restricted room subsets). */
  struct RoomPools {
    Vector<CapacityLimit> limits;

    [[nodiscard]] auto count() const noexcept -> int { return limits.size(); }
    [[nodiscard]] auto ids() const noexcept -> std::ranges::iota_view<PoolId, PoolId> {
      return std::views::iota(0, count());
    }
  };

  /**
   * Pairwise student conflict graph between exams.
   */
  class Conflicts {
  public:
    /** Returns true if `exam_1` and `exam_2` share at least one enrolled student. */
    [[nodiscard]] auto has(ExamId exam_1, ExamId exam_2) const noexcept -> bool {
      return adjacency_[exam_1, exam_2] != 0;
    }

    /** Returns the sorted IDs of exams sharing at least one student with `exam`. */
    [[nodiscard]] auto neighbors(ExamId exam) const noexcept -> Span<const ExamId> {
      return matrix_[exam].indices;
    }

    /** Returns shared student counts aligned 1-to-1 with `neighbors(exam)`. */
    [[nodiscard]] auto shared_students(ExamId exam) const noexcept -> Span<const int> {
      return matrix_[exam].values;
    }

    /** Returns the number of conflicting exams (unweighted degree) of `exam`. */
    [[nodiscard]] auto degree(ExamId exam) const noexcept -> int { return matrix_[exam].size(); }

    /** Returns the sum of shared student counts across all exams conflicting with `exam`. */
    [[nodiscard]] auto weighted_degree(ExamId exam) const noexcept -> int {
      return weighted_degrees_[exam];
    }

    /** Returns total directed conflict entries across all exams (for pre-reserving buffers). */
    [[nodiscard]] auto directed_edge_count() const noexcept -> int {
      return matrix_.num_elements();
    }

  private:
    friend class Builder;

    CsrMatrix<int> matrix_;
    Matrix<uint8_t> adjacency_;
    Vector<int> weighted_degrees_;
  };

  Exams exams;
  Sections sections;
  Rooms rooms;
  Campuses campuses;
  Slots slots;
  Students students;
  RoomPools room_pools;
  Conflicts conflicts;

  ProblemData(const Vector<Exam>& raw_exams, const Vector<Room>& raw_rooms);
  ~ProblemData() = default;
  ProblemData(const ProblemData&) = delete;
  auto operator=(const ProblemData&) -> ProblemData& = delete;
  ProblemData(ProblemData&&) noexcept = default;
  auto operator=(ProblemData&&) noexcept -> ProblemData& = default;

};  // class ProblemData

}  // namespace cetp
