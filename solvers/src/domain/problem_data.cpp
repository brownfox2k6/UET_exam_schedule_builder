#include "domain/problem_data.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ranges>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "domain/exam.hpp"
#include "domain/room.hpp"
#include "domain/room_pool.hpp"
#include "domain/types.hpp"
#include "utils/csr_matrix.hpp"
#include "utils/enumerate.hpp"
#include "utils/exception.hpp"
#include "utils/jagged_array.hpp"
#include "utils/limits.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/subset_sum.hpp"
#include "utils/vector.hpp"

namespace cetp {
namespace {

auto deduplicate_strings(Vector<std::string_view>& values) -> Vector<std::string> {
  std::ranges::sort(values);
  return {values.begin(), std::ranges::unique(values).begin()};
}

template <typename T, typename Key>
auto find_sorted_index(const Vector<T>& sorted_values, const Key& key) noexcept -> int {
  const auto iterator = std::ranges::lower_bound(sorted_values, key);
  assert(iterator != sorted_values.end() && *iterator == key);
  return int(iterator - sorted_values.begin());
}

}  // namespace

class ProblemData::Builder {
public:
  Builder(const Vector<Exam>& raw_exams, const Vector<Room>& raw_rooms, ProblemData& target)
      : raw_exams_(&raw_exams),
        raw_rooms_(&raw_rooms),
        target_(&target) {}

  void run() {
    // Phase 1: Validate inputs and build base entity tables.
    validate_input();
    build_slots();
    build_campuses();
    build_rooms();
    build_students();
    build_exams();

    // Phase 2: Build sections (with pruned room bounds) and student conflict graph.
    build_sections();
    build_conflicts();

    // Phase 3: Group restricted sections into Stage-1 room pools and aggregate exam demands.
    build_room_pools();
    build_exam_pool_demands();
  }

private:
  struct SectionBounds {
    int min_rooms = 0;
    int seat_demand = 0;
  };

  struct SectionRoomScratch {
    Vector<RoomId> section_rooms;
    Vector<RoomId> pruned_rooms;
    Vector<int> campus_capacities;
  };

  // --- Phase 1 ---

  void validate_input() {
    if (raw_exams_->empty()) {
      throw invalid_argument("ProblemData: exams must not be empty");
    }
    if (raw_rooms_->empty()) {
      throw invalid_argument("ProblemData: rooms must not be empty");
    }

    room_ids_.reserve(std::size_t(raw_rooms_->size()));
    for (const auto [room_id, room] : enumerate(*raw_rooms_)) {
      if (!room_ids_.emplace(room.code(), room_id).second) {
        throw invalid_argument("Duplicate room code '{}'", room.code());
      }
    }

    std::unordered_set<std::string_view> unique_exams;
    unique_exams.reserve(std::size_t(raw_exams_->size()));
    for (const Exam& exam : *raw_exams_) {
      if (!unique_exams.emplace(exam.code()).second) {
        throw invalid_argument("Duplicate exam code '{}'", exam.code());
      }
      for (const ExamSection& section : exam.sections()) {
        for (std::string_view room_code : section.eligible_rooms()) {
          if (!room_ids_.contains(room_code)) {
            throw invalid_argument(
                "Exam '{}', section '{}': unknown eligible room code '{}'",
                exam.code(),
                section.code(),
                room_code
            );
          }
        }
      }
    }
  }

  void build_slots() {
    Vector<Timestamp> timestamps;
    for (const Exam& exam : *raw_exams_) {
      timestamps.append_range(exam.eligible_timestamps());
    }
    std::ranges::sort(timestamps);
    const auto [first, last] = std::ranges::unique(timestamps);
    timestamps.erase(first, last);
    target_->slots.timestamps = std::move(timestamps);
  }

  void build_campuses() {
    Vector<std::string_view> room_campuses(
        std::from_range, *raw_rooms_ | std::views::transform(&Room::campus)
    );
    target_->campuses.names = deduplicate_strings(room_campuses);
  }

  void build_rooms() {
    for (const Room& room : *raw_rooms_) {
      target_->rooms.codes.emplace_back(room.code());
      target_->rooms.capacities.push_back(room.capacity());
      target_->rooms.total_capacity += int64_t(room.capacity());
      target_->rooms.campus_ids.push_back(
          find_sorted_index(target_->campuses.names, room.campus())
      );
    }
  }

  void build_students() {
    Vector<std::string_view> all_enrollments;
    for (const Exam& exam : *raw_exams_) {
      for (const ExamSection& section : exam.sections()) {
        all_enrollments.append_range(section.students());
      }
    }
    target_->students.total_enrollments = all_enrollments.size();
    target_->students.codes = deduplicate_strings(all_enrollments);
  }

  void build_exams() {
    int next_section_offset = 0;
    for (const Exam& exam : *raw_exams_) {
      target_->exams.codes.emplace_back(exam.code());
      target_->exams.credits.push_back(exam.credits());
      target_->exams.student_counts.push_back(exam.student_count());
      target_->exams.eligible_slots.append_row(
          exam.eligible_timestamps() | std::views::transform([this](Timestamp timestamp) -> SlotId {
            return find_sorted_index(target_->slots.timestamps, timestamp);
          })
      );

      target_->exams.section_offsets_.push_back(next_section_offset);
      next_section_offset += exam.sections().size();
    }
    target_->exams.section_offsets_.push_back(next_section_offset);
  }

  // --- Phase 2 ---

  void build_sections() {
    SectionRoomScratch scratch;
    SectionId section_id = 0;
    for (const auto [exam_id, exam] : enumerate(*raw_exams_)) {
      for (const ExamSection& section : exam.sections()) {
        target_->sections.codes.emplace_back(section.code());
        target_->sections.exam_ids.push_back(exam_id);
        target_->sections.student_counts.push_back(section.students().size());
        target_->sections.is_single_room.push_back(uint8_t(section.is_single_room()));

        section_students_.append_row(
            section.students()
            | std::views::transform([this](std::string_view student) -> StudentId {
                return find_sorted_index(target_->students.codes, student);
              })
        );

        scratch.section_rooms.assign_range(
            section.eligible_rooms()
            | std::views::transform([this](std::string_view room_code) -> RoomId {
                return room_ids_.at(room_code);
              })
        );

        const SectionBounds bounds = prune_and_bound_section_rooms(exam, section, scratch);
        target_->sections.eligible_rooms.append_row(scratch.pruned_rooms);
        target_->sections.min_rooms.push_back(bounds.min_rooms);
        section_seat_demands_.push_back(bounds.seat_demand);

        if (scratch.pruned_rooms.size() < target_->rooms.count()) {
          restricted_sections_.push_back(section_id);
        }
        ++section_id;
      }
    }
  }

  auto bound_single_room_section(SectionRoomScratch& scratch) const -> SectionBounds {
    int min_capacity = I32_MAX;
    for (RoomId room : scratch.section_rooms) {
      min_capacity = std::min(min_capacity, target_->rooms.capacities[room]);
    }
    scratch.pruned_rooms.assign_range(scratch.section_rooms);
    std::ranges::sort(scratch.pruned_rooms);
    return {.min_rooms = 1, .seat_demand = min_capacity};
  }

  auto prune_and_bound_section_rooms(
      const Exam& exam,
      const ExamSection& section,
      SectionRoomScratch& scratch
  ) const -> SectionBounds {
    assert(!scratch.section_rooms.empty());
    scratch.pruned_rooms.clear();

    if (section.is_single_room()) {
      return bound_single_room_section(scratch);
    }

    std::ranges::sort(
        scratch.section_rooms, {}, [this](RoomId room) -> std::pair<CampusId, RoomId> {
          return {target_->rooms.campus_ids[room], room};
        }
    );

    const int num_students = section.students().size();
    int min_rooms = I32_MAX;
    int seat_demand = I32_MAX;

    for (const auto campus_rooms :
         scratch.section_rooms | std::views::chunk_by([this](RoomId left, RoomId right) -> bool {
           return target_->rooms.campus_ids[left] == target_->rooms.campus_ids[right];
         })) {
      scratch.campus_capacities.clear();
      int64_t campus_capacity = 0;
      for (RoomId room : campus_rooms) {
        const int capacity = target_->rooms.capacities[room];
        scratch.campus_capacities.push_back(capacity);
        campus_capacity += int64_t(capacity);
      }

      if (campus_capacity >= int64_t(num_students)) {
        const auto campus_min_rooms =
            SubsetSum::min_size_to_reach(scratch.campus_capacities, num_students);
        const auto campus_seat_demand =
            SubsetSum::min_sum_to_reach(scratch.campus_capacities, num_students);
        assert(campus_min_rooms.has_value() && campus_seat_demand.has_value());
        min_rooms = std::min(min_rooms, *campus_min_rooms);
        seat_demand = std::min(seat_demand, *campus_seat_demand);
        scratch.pruned_rooms.append_range(campus_rooms);
      }
    }

    if (scratch.pruned_rooms.empty()) {
      throw invalid_argument(
          "Exam '{}', section '{}': no single campus can accommodate {} students",
          exam.code(),
          section.code(),
          num_students
      );
    }

    std::ranges::sort(scratch.pruned_rooms);
    return {.min_rooms = min_rooms, .seat_demand = seat_demand};
  }

  void build_conflicts() {
    const int num_exams = target_->exams.count();
    const JaggedArray<ExamId> exams_by_student = build_exams_by_student();
    Matrix<int> conflicts_matrix(num_exams, num_exams, 0);
    target_->conflicts.adjacency_ = Matrix<uint8_t>(num_exams, num_exams, 0);
    for (StudentId student : target_->students.ids()) {
      const Span<const ExamId> student_exams = exams_by_student[student];
      for (const auto [index, first_exam] : enumerate(student_exams)) {
        for (ExamId second_exam : student_exams.subspan(index + 1)) {
          ++conflicts_matrix[first_exam, second_exam];
          ++conflicts_matrix[second_exam, first_exam];
          target_->conflicts.adjacency_[first_exam, second_exam] = 1;
          target_->conflicts.adjacency_[second_exam, first_exam] = 1;
        }
      }
    }
    target_->conflicts.matrix_ = CsrMatrix<int>(conflicts_matrix);
    target_->conflicts.weighted_degrees_.assign_range(
        target_->exams.ids() | std::views::transform([this](ExamId exam) -> int {
          return std::ranges::fold_left(target_->conflicts.matrix_[exam].values, 0, std::plus{});
        })
    );
  }

  [[nodiscard]] auto build_exams_by_student() const -> JaggedArray<ExamId> {
    return JaggedArray<ExamId>::from_buckets(
        target_->students.count(), [&](const auto& emit) -> void {
          for (ExamId exam : target_->exams.ids()) {
            for (SectionId section : target_->exams.sections_of(exam)) {
              for (StudentId student : section_students_[section]) {
                emit(student, exam);
              }
            }
          }
        }
    );
  }

  // --- Phase 3 ---

  void build_room_pools() {
    section_pool_ids_.assign(target_->sections.count(), GLOBAL_POOL);
    target_->room_pools.limits.push_back(
        {.seats = target_->rooms.total_capacity, .rooms = target_->rooms.count()}
    );

    std::ranges::sort(
        restricted_sections_,
        std::ranges::lexicographical_compare,
        [this](SectionId section) -> Span<const RoomId> {
          return target_->sections.eligible_rooms[section];
        }
    );

    Vector<SectionId> restricted_pool_representatives;
    for (const auto [pool, pool_sections] :
         restricted_sections_
             | std::views::chunk_by([this](SectionId left, SectionId right) -> bool {
                 return std::ranges::equal(
                     target_->sections.eligible_rooms[left], target_->sections.eligible_rooms[right]
                 );
               })
             | enumerate(FIRST_RESTRICTED_POOL)) {
      const SectionId representative = pool_sections.front();
      const Span<const RoomId> pool_rooms = target_->sections.eligible_rooms[representative];
      int64_t pool_capacity = 0;
      for (RoomId room : pool_rooms) {
        pool_capacity += int64_t(target_->rooms.capacities[room]);
      }
      target_->room_pools.limits.push_back({.seats = pool_capacity, .rooms = pool_rooms.size()});
      restricted_pool_representatives.push_back(representative);
      for (SectionId section : pool_sections) {
        section_pool_ids_[section] = pool;
      }
    }

    superset_pools_ = build_superset_pools(restricted_pool_representatives);
  }

  [[nodiscard]] auto build_superset_pools(
      Span<const SectionId> restricted_pool_representatives
  ) const -> JaggedArray<PoolId> {
    // Propagate each restricted pool's demand to every restricted superset pool containing it,
    // enforcing Hall-type necessary capacity bounds across nested room pools (e.g., computer labs
    // inside a campus room pool).
    JaggedArray<PoolId> result;
    result.finish_row();

    for (const auto [pool, representative] :
         enumerate(restricted_pool_representatives, FIRST_RESTRICTED_POOL)) {
      const auto subset_rooms = target_->sections.eligible_rooms[representative];
      for (const auto [candidate, candidate_representative] :
           enumerate(restricted_pool_representatives, FIRST_RESTRICTED_POOL)) {
        if (candidate == pool) {
          result.append(candidate);
          continue;
        }
        const auto candidate_rooms = target_->sections.eligible_rooms[candidate_representative];
        if (subset_rooms.size() < candidate_rooms.size()
            && std::ranges::includes(candidate_rooms, subset_rooms)) {
          result.append(candidate);
        }
      }
      result.finish_row();
    }
    return result;
  }

  void build_exam_pool_demands() {
    Vector<PoolDemand> restricted_demands;
    Vector<PoolDemand> merged_demands;

    for (ExamId exam : target_->exams.ids()) {
      int exam_seat_demand = 0;
      int min_rooms = 0;
      restricted_demands.clear();
      for (SectionId section : target_->exams.sections_of(exam)) {
        const int seat_demand = section_seat_demands_[section];
        exam_seat_demand += seat_demand;
        min_rooms += target_->sections.min_rooms[section];
        const PoolId pool = section_pool_ids_[section];
        if (pool == GLOBAL_POOL) {
          continue;
        }
        for (PoolId target_pool : superset_pools_[pool]) {
          restricted_demands.push_back({
              .pool = target_pool,
              .load = {.min_seats = seat_demand, .min_rooms = target_->sections.min_rooms[section]},
          });
        }
      }

      std::ranges::sort(restricted_demands, {}, &PoolDemand::pool);
      merged_demands.clear();
      merged_demands.push_back({
          .pool = GLOBAL_POOL,
          .load = {.min_seats = exam_seat_demand, .min_rooms = min_rooms},
      });
      for (const PoolDemand& demand : restricted_demands) {
        if (merged_demands.back().pool == demand.pool) {
          merged_demands.back().load += demand.load;
        } else {
          merged_demands.push_back(demand);
        }
      }
      target_->exams.pool_demands.append_row(merged_demands);
    }
  }

  const Vector<Exam>* raw_exams_ = nullptr;
  const Vector<Room>* raw_rooms_ = nullptr;
  ProblemData* target_ = nullptr;

  std::unordered_map<std::string_view, RoomId> room_ids_;
  JaggedArray<StudentId> section_students_;
  Vector<int> section_seat_demands_;
  Vector<SectionId> restricted_sections_;
  Vector<PoolId> section_pool_ids_;
  JaggedArray<PoolId> superset_pools_;
};

ProblemData::ProblemData(const Vector<Exam>& raw_exams, const Vector<Room>& raw_rooms) {
  Builder(raw_exams, raw_rooms, *this).run();
}

}  // namespace cetp
