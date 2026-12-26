#include "domain/problem_data.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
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
    for (RoomId room_id = 0; room_id < raw_rooms_->size(); ++room_id) {
      const std::string_view code = (*raw_rooms_)[room_id].code();
      if (!room_ids_.emplace(code, room_id).second) {
        throw invalid_argument("Duplicate room code '{}'", code);
      }
    }

    std::unordered_set<std::string_view> unique_exams;
    unique_exams.reserve(std::size_t(raw_exams_->size()));
    for (const Exam& exam : *raw_exams_) {
      if (!unique_exams.emplace(exam.code()).second) {
        throw invalid_argument("Duplicate exam code '{}'", exam.code());
      }
      for (const ExamSection& section : exam.sections()) {
        for (std::string_view room_code : section.feasible_rooms()) {
          if (!room_ids_.contains(room_code)) {
            throw invalid_argument(
                "Exam '{}', section '{}': unknown feasible room code '{}'",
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
      timestamps.append_range(exam.feasible_timestamps());
    }
    std::ranges::sort(timestamps);
    const auto [first, last] = std::ranges::unique(timestamps);
    timestamps.erase(first, last);
    target_->slots.timestamps = std::move(timestamps);
  }

  void build_campuses() {
    Vector<std::string_view> unique_campuses;
    for (const Room& room : *raw_rooms_) {
      unique_campuses.push_back(room.campus());
    }
    target_->campuses.names = deduplicate_strings(unique_campuses);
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
    int total_enrollments = 0;
    Vector<std::string_view> all_enrollments;
    for (const Exam& exam : *raw_exams_) {
      total_enrollments += exam.student_count();
      for (const ExamSection& section : exam.sections()) {
        all_enrollments.append_range(section.students());
      }
    }
    target_->students.codes = deduplicate_strings(all_enrollments);
    target_->students.total_enrollments = total_enrollments;
  }

  void build_exams() {
    int next_section_offset = 0;
    for (const Exam& exam : *raw_exams_) {
      target_->exams.codes.emplace_back(exam.code());
      target_->exams.credits.push_back(exam.credits());
      target_->exams.student_counts.push_back(exam.student_count());
      for (Timestamp timestamp : exam.feasible_timestamps()) {
        target_->exams.feasible_slots.append(
            find_sorted_index(target_->slots.timestamps, timestamp)
        );
      }
      target_->exams.feasible_slots.finish_row();

      target_->exams.section_offsets_.push_back(next_section_offset);
      next_section_offset += exam.sections().size();
    }
    target_->exams.section_offsets_.push_back(next_section_offset);
  }

  // --- Phase 2 ---

  void build_sections() {
    SectionRoomScratch scratch;
    ExamId exam_id = 0;
    SectionId section_id = 0;
    for (const Exam& exam : *raw_exams_) {
      for (const ExamSection& section : exam.sections()) {
        target_->sections.codes.emplace_back(section.code());
        target_->sections.exam_ids.push_back(exam_id);
        target_->sections.student_counts.push_back(section.students().size());
        target_->sections.is_single_room.push_back(uint8_t(section.single_room()));

        for (std::string_view student : section.students()) {
          section_students_.append(find_sorted_index(target_->students.codes, student));
        }
        section_students_.finish_row();

        scratch.section_rooms.clear();
        for (std::string_view room_code : section.feasible_rooms()) {
          const auto room_iterator = room_ids_.find(room_code);
          assert(room_iterator != room_ids_.end());
          scratch.section_rooms.push_back(room_iterator->second);
        }

        const SectionBounds bounds = prune_and_bound_section_rooms(exam, section, scratch);
        target_->sections.feasible_rooms.append_row(scratch.pruned_rooms);
        target_->sections.min_rooms.push_back(bounds.min_rooms);
        section_seat_demands_.push_back(bounds.seat_demand);

        if (scratch.pruned_rooms.size() < target_->rooms.count()) {
          restricted_sections_.push_back(section_id);
        }
        ++section_id;
      }
      ++exam_id;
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

    if (section.single_room()) {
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

    int campus_begin = 0;
    while (campus_begin < scratch.section_rooms.size()) {
      const CampusId campus = target_->rooms.campus_ids[scratch.section_rooms[campus_begin]];
      int campus_end = campus_begin + 1;
      while (campus_end < scratch.section_rooms.size()
             && target_->rooms.campus_ids[scratch.section_rooms[campus_end]] == campus) {
        ++campus_end;
      }

      const auto campus_rooms = Span<const RoomId>(scratch.section_rooms)
                                    .subspan(campus_begin, campus_end - campus_begin);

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

      campus_begin = campus_end;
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
      for (int index = 0; index < student_exams.size(); ++index) {
        const ExamId first_exam = student_exams[index];
        for (ExamId second_exam : student_exams.subspan(index + 1)) {
          ++conflicts_matrix[first_exam, second_exam];
          ++conflicts_matrix[second_exam, first_exam];
          target_->conflicts.adjacency_[first_exam, second_exam] = 1;
          target_->conflicts.adjacency_[second_exam, first_exam] = 1;
        }
      }
    }

    target_->conflicts.matrix_ = CsrMatrix<int>(conflicts_matrix);
    for (ExamId exam : target_->exams.ids()) {
      const int count =
          std::ranges::fold_left(target_->conflicts.matrix_[exam].values, 0, std::plus{});
      target_->conflicts.weighted_degrees_.push_back(count);
    }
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
          return target_->sections.feasible_rooms[section];
        }
    );

    Vector<SectionId> pool_representative_sections = {INVALID_SECTION};
    PoolId current_pool = GLOBAL_POOL;
    Span<const RoomId> previous_rooms;
    for (SectionId section : restricted_sections_) {
      const auto candidate_rooms = target_->sections.feasible_rooms[section];
      if (previous_rooms.empty() || !std::ranges::equal(candidate_rooms, previous_rooms)) {
        ++current_pool;
        int64_t pool_capacity = 0;
        for (RoomId room : candidate_rooms) {
          pool_capacity += int64_t(target_->rooms.capacities[room]);
        }
        target_->room_pools.limits.push_back(
            {.seats = pool_capacity, .rooms = candidate_rooms.size()}
        );
        pool_representative_sections.push_back(section);
        previous_rooms = candidate_rooms;
      }
      section_pool_ids_[section] = current_pool;
    }

    superset_pools_ = build_superset_pools(pool_representative_sections);
  }

  [[nodiscard]] auto build_superset_pools(
      const Vector<SectionId>& pool_representative_sections
  ) const -> JaggedArray<PoolId> {
    // Propagate each restricted pool's demand to every restricted superset pool containing it,
    // enforcing Hall-type necessary capacity bounds across nested room pools (e.g., computer labs
    // inside a campus room pool).
    const int num_room_pools = pool_representative_sections.size();
    JaggedArray<PoolId> result;
    result.finish_row();

    for (PoolId pool = FIRST_RESTRICTED_POOL; pool < num_room_pools; ++pool) {
      const auto subset_rooms =
          target_->sections.feasible_rooms[pool_representative_sections[pool]];
      for (PoolId candidate = FIRST_RESTRICTED_POOL; candidate < num_room_pools; ++candidate) {
        if (candidate == pool) {
          result.append(candidate);
          continue;
        }
        const auto candidate_rooms =
            target_->sections.feasible_rooms[pool_representative_sections[candidate]];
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
              .load = {.students = seat_demand, .min_rooms = target_->sections.min_rooms[section]},
          });
        }
      }

      std::ranges::sort(restricted_demands, {}, &PoolDemand::pool);
      merged_demands.clear();
      merged_demands.push_back({
          .pool = GLOBAL_POOL,
          .load = {.students = exam_seat_demand, .min_rooms = min_rooms},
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
