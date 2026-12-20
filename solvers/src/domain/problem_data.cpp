#include "domain/problem_data.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <ranges>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "domain/exam.hpp"
#include "domain/room.hpp"
#include "domain/types.hpp"
#include "utils/csr_matrix.hpp"
#include "utils/exception.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/span.hpp"
#include "utils/subset_sum.hpp"
#include "utils/vector.hpp"

namespace cetp {
namespace {

auto validate_input(const Vector<Exam>& exams, const Vector<Room>& rooms)
    -> std::unordered_map<std::string_view, RoomId> {
  if (exams.empty()) {
    throw invalid_argument("ProblemData: exams must not be empty");
  }
  if (rooms.empty()) {
    throw invalid_argument("ProblemData: rooms must not be empty");
  }

  const int num_rooms = rooms.size();

  std::unordered_map<std::string_view, RoomId> room_ids;
  room_ids.reserve(size_t(num_rooms));
  for (RoomId room_id = 0; room_id < num_rooms; ++room_id) {
    const std::string_view code = rooms[room_id].code();
    if (!room_ids.emplace(code, room_id).second) {
      throw invalid_argument("Duplicate room code '{}'", code);
    }
  }

  std::unordered_set<std::string_view> unique_exams;
  unique_exams.reserve(size_t(exams.size()));
  for (const Exam& exam : exams) {
    if (!unique_exams.emplace(exam.code()).second) {
      throw invalid_argument("Duplicate exam code '{}'", exam.code());
    }
    for (const ExamSection& section : exam.sections()) {
      for (std::string_view room_code : section.feasible_rooms()) {
        if (!room_ids.contains(room_code)) {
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

  return room_ids;
}

void populate_exams(ProblemData& data, const Vector<Exam>& exams) {
  assert(!exams.empty());

  data.num_exams = exams.size();

  data.exam_codes.reserve(data.num_exams);
  data.exam_credits.reserve(data.num_exams);
  data.exam_student_counts.reserve(data.num_exams);

  for (const Exam& exam : exams) {
    data.num_sections += exam.sections().size();
    data.num_enrollments += exam.student_count();

    data.exam_codes.emplace_back(exam.code());
    data.exam_credits.push_back(exam.credits());
    data.exam_student_counts.push_back(exam.student_count());
  }
}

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

void populate_students(ProblemData& data, const Vector<Exam>& exams) {
  Vector<std::string_view> all_enrollments;
  all_enrollments.reserve(data.num_enrollments);
  for (const Exam& exam : exams) {
    for (const ExamSection& section : exam.sections()) {
      all_enrollments.append_range(section.students());
    }
  }
  data.student_codes = deduplicate_strings(all_enrollments);
  data.num_students = data.student_codes.size();
}

auto populate_sections(ProblemData& data, const Vector<Exam>& exams) -> JaggedArray<StudentId> {
  data.exam_section_offsets.reserve(data.num_exams + 1);
  data.section_to_exam.reserve(data.num_sections);
  data.section_codes.reserve(data.num_sections);
  data.section_student_counts.reserve(data.num_sections);
  data.section_single_room.reserve(data.num_sections);

  JaggedArray<StudentId> section_students;
  section_students.reserve_num_rows(data.num_sections);
  section_students.reserve_num_elements(data.num_enrollments);

  ExamId exam_index = 0;
  for (const Exam& exam : exams) {
    data.exam_section_offsets.push_back(data.section_to_exam.size());
    for (const ExamSection& section : exam.sections()) {
      data.section_to_exam.push_back(exam_index);
      data.section_codes.emplace_back(section.code());
      data.section_student_counts.push_back(section.students().size());
      data.section_single_room.push_back(section.single_room());
      for (std::string_view student : section.students()) {
        section_students.append(find_sorted_index(data.student_codes, student));
      }
      section_students.finish_row();
    }
    ++exam_index;
  }
  data.exam_section_offsets.push_back(data.num_sections);
  return section_students;
}

auto build_exams_by_student(const ProblemData& data, const JaggedArray<StudentId>& section_students)
    -> JaggedArray<ExamId> {
  Vector<int> offsets(data.num_students + 1, 0);
  for (SectionId section : data.sections()) {
    for (StudentId student : section_students[section]) {
      ++offsets[student + 1];
    }
  }
  for (StudentId student : data.students()) {
    offsets[student + 1] += offsets[student];
  }
  Vector<ExamId> values(data.num_enrollments);
  Vector<int> cursor = offsets;
  for (ExamId exam : data.exams()) {
    for (SectionId section : data.sections_of_exam(exam)) {
      for (StudentId student : section_students[section]) {
        values[cursor[student]++] = exam;
      }
    }
  }
  return {std::move(values), std::move(offsets)};
}

void populate_conflicts(ProblemData& data, const JaggedArray<StudentId>& section_students) {
  const JaggedArray<ExamId> exams_by_student = build_exams_by_student(data, section_students);

  data.conflicts_matrix = Matrix<int>(data.num_exams, data.num_exams, 0);
  for (StudentId student : data.students()) {
    const auto exams = exams_by_student[student];
    for (int first_index = 0; first_index < exams.size(); ++first_index) {
      for (int second_index = first_index + 1; second_index < exams.size(); ++second_index) {
        ++data.conflicts_matrix[exams[first_index], exams[second_index]];
        ++data.conflicts_matrix[exams[second_index], exams[first_index]];
      }
    }
  }

  data.conflicts_csr = CsrMatrix<int>(data.conflicts_matrix);

  data.weighted_conflict_degrees.reserve(data.num_exams);
  for (ExamId exam : data.exams()) {
    const auto row = data.conflicts_csr[exam].values;
    const int count = std::accumulate(row.begin(), row.end(), 0);
    data.weighted_conflict_degrees.push_back(count);
  }
}

void populate_rooms(ProblemData& data, const Vector<Room>& rooms) {
  assert(!rooms.empty());

  data.num_rooms = rooms.size();

  data.room_codes.reserve(data.num_rooms);
  data.room_capacities.reserve(data.num_rooms);

  Vector<std::string_view> unique_locations;
  unique_locations.reserve(data.num_rooms);
  for (const Room& room : rooms) {
    data.room_codes.emplace_back(room.code());
    data.room_capacities.push_back(room.capacity());
    data.total_room_capacity += int64_t(room.capacity());
    unique_locations.push_back(room.location());
  }

  data.location_names = deduplicate_strings(unique_locations);
  data.num_locations = data.location_names.size();

  data.room_location_ids.reserve(data.num_rooms);
  for (const Room& room : rooms) {
    data.room_location_ids.push_back(find_sorted_index(data.location_names, room.location()));
  }
}

void populate_timestamps(ProblemData& data, const Vector<Exam>& exams) {
  int count = 0;
  for (const Exam& exam : exams) {
    count += exam.feasible_timestamps().size();
  }
  Vector<Timestamp> timestamps;
  timestamps.reserve(count);
  for (const Exam& exam : exams) {
    timestamps.append_range(exam.feasible_timestamps());
  }
  std::ranges::sort(timestamps);
  const auto [first, last] = std::ranges::unique(timestamps);
  timestamps.erase(first, last);

  data.num_slots = timestamps.size();
  data.slot_timestamps = std::move(timestamps);
}

void populate_feasible_slots(ProblemData& data, const Vector<Exam>& exams) {
  int total_num_feasible_slots = 0;
  for (const Exam& exam : exams) {
    total_num_feasible_slots += exam.feasible_timestamps().size();
  }
  data.feasible_slots_by_exam.reserve_num_rows(data.num_exams);
  data.feasible_slots_by_exam.reserve_num_elements(total_num_feasible_slots);
  for (const Exam& exam : exams) {
    for (Timestamp timestamp : exam.feasible_timestamps()) {
      data.feasible_slots_by_exam.append(find_sorted_index(data.slot_timestamps, timestamp));
    }
    data.feasible_slots_by_exam.finish_row();
  }
}

struct SectionBounds {
  int min_rooms = 0;
  int seat_demand = 0;
};

struct SectionRoomScratch {
  Vector<RoomId> section_rooms;
  Vector<RoomId> pruned_rooms;
  Vector<int> campus_capacities;
};

struct SectionDemands {
  Vector<int> seat_demands;
  Vector<SectionId> restricted_sections;
};

struct SectionPoolInfo {
  Vector<PoolId> pool_ids;
  Vector<int> seat_demands;
  JaggedArray<PoolId> superset_pools;
};

auto bound_single_room_section(const ProblemData& data, SectionRoomScratch& scratch)
    -> SectionBounds {
  int min_capacity = INT_MAX;
  for (RoomId room : scratch.section_rooms) {
    const int capacity = data.room_capacities[room];
    assert(capacity > 0);
    min_capacity = std::min(min_capacity, capacity);
  }
  scratch.pruned_rooms.assign_range(scratch.section_rooms);
  std::ranges::sort(scratch.pruned_rooms);
  return {.min_rooms = 1, .seat_demand = min_capacity};
}

auto prune_and_bound_section_rooms(
    const ProblemData& data,
    SectionId section,
    SectionRoomScratch& scratch
) -> SectionBounds {
  assert(!scratch.section_rooms.empty());
  scratch.pruned_rooms.clear();

  if (data.section_single_room[section]) {
    return bound_single_room_section(data, scratch);
  }

  std::ranges::sort(scratch.section_rooms, [&data](RoomId left_room, RoomId right_room) -> bool {
    const CampusId left_campus = data.room_location_ids[left_room];
    const CampusId right_campus = data.room_location_ids[right_room];
    return (left_campus != right_campus) ? (left_campus < right_campus) : (left_room < right_room);
  });

  const int students = data.section_student_counts[section];
  int min_rooms = INT_MAX;
  int seat_demand = INT_MAX;

  int campus_begin = 0;
  while (campus_begin < scratch.section_rooms.size()) {
    const CampusId campus = data.room_location_ids[scratch.section_rooms[campus_begin]];
    int campus_end = campus_begin + 1;
    while (campus_end < scratch.section_rooms.size()
           && data.room_location_ids[scratch.section_rooms[campus_end]] == campus) {
      ++campus_end;
    }

    scratch.campus_capacities.clear();
    int64_t campus_capacity = 0;
    for (int index = campus_begin; index < campus_end; ++index) {
      const int capacity = data.room_capacities[scratch.section_rooms[index]];
      assert(capacity > 0);
      scratch.campus_capacities.push_back(capacity);
      campus_capacity += int64_t(capacity);
    }

    if (campus_capacity >= int64_t(students)) {
      const auto campus_min_rooms =
          SubsetSum::min_size_to_reach(scratch.campus_capacities, students);
      const auto campus_seat_demand =
          SubsetSum::min_sum_to_reach(scratch.campus_capacities, students);
      assert(campus_min_rooms.has_value() && campus_seat_demand.has_value());
      min_rooms = std::min(min_rooms, *campus_min_rooms);
      seat_demand = std::min(seat_demand, *campus_seat_demand);
      for (int index = campus_begin; index < campus_end; ++index) {
        scratch.pruned_rooms.push_back(scratch.section_rooms[index]);
      }
    }

    campus_begin = campus_end;
  }

  if (scratch.pruned_rooms.empty()) {
    const ExamId exam = data.section_to_exam[section];
    throw invalid_argument(
        "Exam '{}', section '{}': no single campus can accommodate {} students",
        data.exam_codes[exam],
        data.section_codes[section],
        students
    );
  }

  std::ranges::sort(scratch.pruned_rooms);
  return {.min_rooms = min_rooms, .seat_demand = seat_demand};
}

auto populate_feasible_rooms_and_demands(
    ProblemData& data,
    const Vector<Exam>& exams,
    const std::unordered_map<std::string_view, RoomId>& room_ids
) -> SectionDemands {
  int total_num_feasible_rooms = 0;
  for (const Exam& exam : exams) {
    for (const ExamSection& section : exam.sections()) {
      total_num_feasible_rooms += section.feasible_rooms().size();
    }
  }
  data.feasible_rooms_by_section.reserve_num_rows(data.num_sections);
  data.feasible_rooms_by_section.reserve_num_elements(total_num_feasible_rooms);
  data.section_min_rooms.resize(data.num_sections);

  Vector<int> section_seat_demands(data.num_sections, 0);
  Vector<SectionId> restricted_sections;
  restricted_sections.reserve(data.num_sections);

  SectionRoomScratch scratch;

  SectionId section_index = 0;
  for (const Exam& exam : exams) {
    for (const ExamSection& section : exam.sections()) {
      scratch.section_rooms.clear();
      scratch.section_rooms.reserve(section.feasible_rooms().size());
      for (std::string_view room_code : section.feasible_rooms()) {
        const auto room_iterator = room_ids.find(room_code);
        assert(room_iterator != room_ids.end());
        scratch.section_rooms.push_back(room_iterator->second);
      }

      const SectionBounds bounds = prune_and_bound_section_rooms(data, section_index, scratch);
      data.feasible_rooms_by_section.append_row(scratch.pruned_rooms);
      data.section_min_rooms[section_index] = bounds.min_rooms;
      section_seat_demands[section_index] = bounds.seat_demand;

      if (scratch.pruned_rooms.size() < data.num_rooms) {
        restricted_sections.push_back(section_index);
      }
      ++section_index;
    }
  }

  return {
      .seat_demands = std::move(section_seat_demands),
      .restricted_sections = std::move(restricted_sections),
  };
}

auto build_superset_pools(
    const ProblemData& data,
    const Vector<SectionId>& pool_representative_sections
) -> JaggedArray<PoolId> {
  // Propagate each restricted pool's demand to every restricted superset pool containing it,
  // enforcing Hall-type necessary capacity bounds across nested room pools (e.g., computer labs
  // inside a campus room pool).
  JaggedArray<PoolId> superset_pools;
  superset_pools.reserve_num_rows(data.num_room_pools);
  superset_pools.reserve_num_elements(data.num_room_pools - 1);
  superset_pools.finish_row();

  for (PoolId pool = FIRST_RESTRICTED_POOL; pool < data.num_room_pools; ++pool) {
    const auto subset_rooms = data.feasible_rooms_by_section[pool_representative_sections[pool]];
    for (PoolId candidate = FIRST_RESTRICTED_POOL; candidate < data.num_room_pools; ++candidate) {
      if (candidate == pool) {
        superset_pools.append(candidate);
        continue;
      }
      const auto candidate_rooms =
          data.feasible_rooms_by_section[pool_representative_sections[candidate]];
      if (subset_rooms.size() < candidate_rooms.size()
          && std::ranges::includes(candidate_rooms, subset_rooms)) {
        superset_pools.append(candidate);
      }
    }
    superset_pools.finish_row();
  }
  return superset_pools;
}

auto populate_section_pools(ProblemData& data, SectionDemands section_demands) -> SectionPoolInfo {
  auto& [section_seat_demands, restricted_sections] = section_demands;
  Vector<PoolId> section_pool_ids(data.num_sections, GLOBAL_POOL);
  data.pool_limits.push_back({.seats = data.total_room_capacity, .rooms = data.num_rooms});

  std::ranges::sort(
      restricted_sections, [&data](SectionId left_section, SectionId right_section) -> bool {
        return std::ranges::lexicographical_compare(
            data.feasible_rooms_by_section[left_section],
            data.feasible_rooms_by_section[right_section]
        );
      }
  );

  Vector<SectionId> pool_representative_sections = {INVALID_SECTION};
  PoolId current_pool = GLOBAL_POOL;
  Span<const RoomId> previous_rooms;
  for (SectionId section : restricted_sections) {
    const auto rooms = data.feasible_rooms_by_section[section];
    if (previous_rooms.empty() || !std::ranges::equal(rooms, previous_rooms)) {
      ++current_pool;
      int64_t pool_capacity = 0;
      for (RoomId room : rooms) {
        pool_capacity += int64_t(data.room_capacities[room]);
      }
      data.pool_limits.push_back({.seats = pool_capacity, .rooms = rooms.size()});
      pool_representative_sections.push_back(section);
      previous_rooms = rooms;
    }
    section_pool_ids[section] = current_pool;
  }
  data.num_room_pools = data.pool_limits.size();

  return {
      .pool_ids = std::move(section_pool_ids),
      .seat_demands = std::move(section_seat_demands),
      .superset_pools = build_superset_pools(data, pool_representative_sections),
  };
}

void populate_exam_pool_demands(ProblemData& data, const SectionPoolInfo& section_pools) {
  data.exam_pool_demands.reserve_num_rows(data.num_exams);
  Vector<PoolDemand> restricted_demands;
  Vector<PoolDemand> merged_demands;

  for (ExamId exam : data.exams()) {
    int exam_seat_demand = 0;
    int min_rooms = 0;
    restricted_demands.clear();
    for (SectionId section : data.sections_of_exam(exam)) {
      const int seat_demand = section_pools.seat_demands[section];
      exam_seat_demand += seat_demand;
      min_rooms += data.section_min_rooms[section];
      const PoolId pool = section_pools.pool_ids[section];
      if (pool == GLOBAL_POOL) {
        continue;
      }
      for (PoolId target_pool : section_pools.superset_pools[pool]) {
        restricted_demands.push_back({
            .pool = target_pool,
            .load = {.students = seat_demand, .min_rooms = data.section_min_rooms[section]},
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
    data.exam_pool_demands.append_row(merged_demands);
  }
}

void populate_capacity_pools(ProblemData& data, SectionDemands section_demands) {
  const SectionPoolInfo section_pools = populate_section_pools(data, std::move(section_demands));
  populate_exam_pool_demands(data, section_pools);
}

}  // namespace

ProblemData::ProblemData(const Vector<Exam>& exams, const Vector<Room>& rooms) {
  const auto room_ids = validate_input(exams, rooms);
  populate_exams(*this, exams);
  populate_students(*this, exams);
  const JaggedArray<StudentId> section_students = populate_sections(*this, exams);
  populate_conflicts(*this, section_students);
  populate_rooms(*this, rooms);
  populate_timestamps(*this, exams);
  populate_feasible_slots(*this, exams);
  SectionDemands section_demands = populate_feasible_rooms_and_demands(*this, exams, room_ids);
  populate_capacity_pools(*this, std::move(section_demands));
}

auto ProblemData::sections_of_exam(ExamId exam) const noexcept
    -> std::ranges::iota_view<SectionId, SectionId> {
  assert(exam >= 0 && exam < num_exams);
  return std::views::iota(exam_section_offsets[exam], exam_section_offsets[exam + 1]);
}

}  // namespace cetp
