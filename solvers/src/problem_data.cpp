#include "problem_data.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "exam.hpp"
#include "room.hpp"
#include "utils/csr_matrix.hpp"
#include "utils/jagged_array.hpp"
#include "utils/matrix.hpp"
#include "utils/vector.hpp"

namespace cetp {
namespace {

auto validate_input(const Vector<Exam>& exams, const Vector<Room>& rooms)
    -> std::unordered_map<std::string_view, int> {
  if (exams.empty()) {
    throw std::invalid_argument("ProblemData: exams must not be empty");
  }
  if (rooms.empty()) {
    throw std::invalid_argument("ProblemData: rooms must not be empty");
  }

  const int num_rooms = rooms.size();

  std::unordered_map<std::string_view, int> room_ids;
  room_ids.reserve(size_t(num_rooms));
  for (int room_id = 0; room_id < num_rooms; ++room_id) {
    const std::string_view code = rooms[room_id].code();
    if (!room_ids.emplace(code, room_id).second) {
      throw std::invalid_argument(std::format("ProblemData: duplicate room code '{}'", code));
    }
  }

  std::unordered_set<std::string_view> unique_exams;
  unique_exams.reserve(size_t(exams.size()));
  for (const Exam& exam : exams) {
    if (!unique_exams.emplace(exam.code).second) {
      throw std::invalid_argument(std::format("ProblemData: duplicate exam code '{}'", exam.code));
    }
    for (const ExamSection& section : exam.sections) {
      for (std::string_view room_code : section.feasible_rooms) {
        if (!room_ids.contains(room_code)) {
          throw std::invalid_argument(
              std::format("Section '{}': unknown feasible room code '{}'", section.code, room_code)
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
    data.num_sections += exam.sections.size();
    data.num_enrollments += exam.student_count;

    data.exam_codes.emplace_back(exam.code);
    data.exam_credits.push_back(exam.credits);
    data.exam_student_counts.push_back(exam.student_count);
  }
}

void populate_students(ProblemData& data, const Vector<Exam>& exams) {
  Vector<std::string_view> all_enrollments;
  all_enrollments.reserve(data.num_enrollments);
  for (const Exam& exam : exams) {
    for (const ExamSection& section : exam.sections) {
      for (std::string_view student : section.students) {
        all_enrollments.push_back(student);
      }
    }
  }
  // Deduplicate enrollments to build sorted unique student IDs.
  std::ranges::sort(all_enrollments);
  const auto unique_end = std::ranges::unique(all_enrollments).begin();
  data.num_students = int(unique_end - all_enrollments.begin());
  data.student_codes.reserve(data.num_students);
  for (std::string_view student : std::ranges::subrange(all_enrollments.begin(), unique_end)) {
    data.student_codes.emplace_back(student);
  }
}

auto find_student_id(const Vector<std::string>& student_codes, std::string_view student) noexcept
    -> int {
  const auto student_iterator = std::ranges::lower_bound(student_codes, student);
  assert(student_iterator != student_codes.end() && *student_iterator == student);
  return int(student_iterator - student_codes.begin());
}

auto populate_sections(ProblemData& data, const Vector<Exam>& exams) -> JaggedArray<int> {
  data.exam_section_offsets.reserve(data.num_exams + 1);
  data.section_to_exam.reserve(data.num_sections);
  data.section_codes.reserve(data.num_sections);
  data.section_student_counts.reserve(data.num_sections);

  JaggedArray<int> section_students;
  section_students.reserve_num_rows(data.num_sections);
  section_students.reserve_num_elements(data.num_enrollments);

  int exam_index = 0;
  for (const Exam& exam : exams) {
    data.exam_section_offsets.push_back(data.section_to_exam.size());
    for (const ExamSection& section : exam.sections) {
      data.section_to_exam.push_back(exam_index);
      data.section_codes.emplace_back(section.code);
      data.section_student_counts.emplace_back(section.students.size());
      for (std::string_view student : section.students) {
        section_students.append(find_student_id(data.student_codes, student));
      }
      section_students.finish_row();
    }
    ++exam_index;
  }
  data.exam_section_offsets.push_back(data.num_sections);
  return section_students;
}

auto build_exams_by_student(const ProblemData& data, const JaggedArray<int>& section_students)
    -> JaggedArray<int> {
  Vector<int> offsets(data.num_students + 1, 0);
  for (int section : data.sections()) {
    for (int student : section_students[section]) {
      ++offsets[student + 1];
    }
  }
  for (int student : data.students()) {
    offsets[student + 1] += offsets[student];
  }
  Vector<int> values(data.num_enrollments);
  Vector<int> cursor = offsets;
  for (int exam : data.exams()) {
    for (int section : data.sections_of_exam(exam)) {
      for (int student : section_students[section]) {
        values[cursor[student]++] = exam;
      }
    }
  }
  return {std::move(values), std::move(offsets)};
}

void populate_conflicts(ProblemData& data, const JaggedArray<int>& section_students) {
  const JaggedArray<int> exams_by_student = build_exams_by_student(data, section_students);

  data.conflicts_matrix = Matrix<int>(data.num_exams, data.num_exams, 0);
  for (int student : data.students()) {
    const auto exams = exams_by_student[student];
    for (int i = 0; i < exams.size(); ++i) {
      for (int j = i + 1; j < exams.size(); ++j) {
        ++data.conflicts_matrix[exams[i], exams[j]];
        ++data.conflicts_matrix[exams[j], exams[i]];
      }
    }
  }

  data.conflicts_csr = CsrMatrix<int>(data.conflicts_matrix);

  data.weighted_conflict_degrees.reserve(data.num_exams);
  for (int exam : data.exams()) {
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

  std::ranges::sort(unique_locations);
  const auto unique_end = std::ranges::unique(unique_locations).begin();
  data.num_locations = int(unique_end - unique_locations.begin());
  data.location_names.reserve(data.num_locations);
  for (std::string_view location : std::ranges::subrange(unique_locations.begin(), unique_end)) {
    data.location_names.emplace_back(location);
  }

  data.room_location_ids.reserve(data.num_rooms);
  for (const Room& room : rooms) {
    const auto location_iterator =
        // NOLINTNEXTLINE(modernize-use-ranges) -- clangd strict-includes flags
        // std::ranges::lower_bound on Apple libc++.
        std::lower_bound(data.location_names.begin(), data.location_names.end(), room.location());
    assert(location_iterator != data.location_names.end() && *location_iterator == room.location());
    data.room_location_ids.push_back(int(location_iterator - data.location_names.begin()));
  }
}

void populate_timestamps(ProblemData& data, const Vector<Exam>& exams) {
  int count = 0;
  for (const Exam& exam : exams) {
    count += exam.feasible_timestamps.size();
  }
  Vector<int64_t> timestamps;
  timestamps.reserve(count);
  for (const Exam& exam : exams) {
    for (int64_t timestamp : exam.feasible_timestamps) {
      timestamps.push_back(timestamp);
    }
  }
  std::ranges::sort(timestamps);
  const auto unique_end = std::ranges::unique(timestamps).begin();
  timestamps.erase(unique_end, timestamps.end());

  data.num_slots = timestamps.size();
  data.slot_timestamps = std::move(timestamps);
}

void populate_feasible_slots(ProblemData& data, const Vector<Exam>& exams) {
  int total_num_feasible_slots = 0;
  for (const Exam& exam : exams) {
    total_num_feasible_slots += exam.feasible_timestamps.size();
  }
  data.feasible_slots_by_exam.reserve_num_rows(data.num_exams);
  data.feasible_slots_by_exam.reserve_num_elements(total_num_feasible_slots);
  for (const Exam& exam : exams) {
    for (int64_t timestamp : exam.feasible_timestamps) {
      const auto slot_iterator =
          // NOLINTNEXTLINE(modernize-use-ranges) -- clangd strict-includes flags
          // std::ranges::lower_bound on Apple libc++.
          std::lower_bound(data.slot_timestamps.begin(), data.slot_timestamps.end(), timestamp);
      assert(slot_iterator != data.slot_timestamps.end() && *slot_iterator == timestamp);
      const int timeslot = int(slot_iterator - data.slot_timestamps.begin());
      data.feasible_slots_by_exam.append(timeslot);
    }
    data.feasible_slots_by_exam.finish_row();
  }
}

void populate_feasible_rooms(
    ProblemData& data,
    const Vector<Exam>& exams,
    const std::unordered_map<std::string_view, int>& room_ids
) {
  int total_num_feasible_rooms = 0;
  for (const Exam& exam : exams) {
    for (const ExamSection& section : exam.sections) {
      total_num_feasible_rooms += section.feasible_rooms.size();
    }
  }
  data.feasible_rooms_by_section.reserve_num_rows(data.num_sections);
  data.feasible_rooms_by_section.reserve_num_elements(total_num_feasible_rooms);

  Vector<int> section_rooms;
  for (const Exam& exam : exams) {
    for (const ExamSection& section : exam.sections) {
      section_rooms.clear();
      section_rooms.reserve(section.feasible_rooms.size());
      for (std::string_view room_code : section.feasible_rooms) {
        const auto room_iterator = room_ids.find(room_code);
        assert(room_iterator != room_ids.end());
        section_rooms.push_back(room_iterator->second);
      }
      std::ranges::sort(section_rooms);
      data.feasible_rooms_by_section.append_row(section_rooms);
    }
  }
}

auto populate_section_pools(ProblemData& data) -> Vector<int> {
  data.section_min_rooms.resize(data.num_sections);
  Vector<int> section_pool_ids(data.num_sections, 0);
  data.pool_limits.push_back({.seats = data.total_room_capacity, .rooms = data.num_rooms});

  Vector<int> restricted_sections;
  restricted_sections.reserve(data.num_sections);

  for (int section : data.sections()) {
    const auto feasible = data.feasible_rooms_by_section[section];
    assert(!feasible.empty());
    int max_capacity = 0;
    for (int room : feasible) {
      max_capacity = std::max(max_capacity, data.room_capacities[room]);
    }
    assert(max_capacity > 0);
    const int students = data.section_student_counts[section];
    data.section_min_rooms[section] = ((students - 1) / max_capacity) + 1;

    if (feasible.size() < data.num_rooms) {
      restricted_sections.push_back(section);
    }
  }

  std::ranges::sort(restricted_sections, [&data](int left_section, int right_section) -> bool {
    const auto left_rooms = data.feasible_rooms_by_section[left_section];
    const auto right_rooms = data.feasible_rooms_by_section[right_section];
    return std::ranges::lexicographical_compare(left_rooms, right_rooms);
  });

  int current_pool = 0;
  for (int index = 0; index < restricted_sections.size(); ++index) {
    const int section = restricted_sections[index];
    const auto rooms = data.feasible_rooms_by_section[section];
    const bool starts_new_pool = index == 0
                                 || !std::ranges::equal(
                                     rooms,
                                     data.feasible_rooms_by_section[restricted_sections[index - 1]]
                                 );
    if (starts_new_pool) {
      ++current_pool;
      int64_t pool_capacity = 0;
      for (int room : rooms) {
        pool_capacity += int64_t(data.room_capacities[room]);
      }
      data.pool_limits.push_back({.seats = pool_capacity, .rooms = rooms.size()});
    }
    section_pool_ids[section] = current_pool;
  }
  data.num_room_pools = data.pool_limits.size();
  return section_pool_ids;
}

void populate_exam_pool_demands(ProblemData& data, const Vector<int>& section_pool_ids) {
  data.exam_pool_demands.reserve_num_rows(data.num_exams);
  Vector<PoolDemand> restricted_demands;
  Vector<PoolDemand> merged_demands;

  for (int exam : data.exams()) {
    int min_rooms = 0;
    restricted_demands.clear();
    for (int section : data.sections_of_exam(exam)) {
      min_rooms += data.section_min_rooms[section];
      const int pool = section_pool_ids[section];
      if (pool > 0) {
        restricted_demands.push_back({
            .pool = pool,
            .load = {
                .students = data.section_student_counts[section],
                .min_rooms = data.section_min_rooms[section]
            },
        });
      }
    }

    std::ranges::sort(restricted_demands, {}, &PoolDemand::pool);
    merged_demands.clear();
    merged_demands.push_back({
        .pool = 0,
        .load = {.students = data.exam_student_counts[exam], .min_rooms = min_rooms},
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

void populate_capacity_pools(ProblemData& data) {
  const Vector<int> section_pool_ids = populate_section_pools(data);
  populate_exam_pool_demands(data, section_pool_ids);
}

}  // namespace

ProblemData::ProblemData(const Vector<Exam>& exams, const Vector<Room>& rooms) {
  const auto room_ids = validate_input(exams, rooms);
  populate_exams(*this, exams);
  populate_students(*this, exams);
  const JaggedArray<int> section_students = populate_sections(*this, exams);
  populate_conflicts(*this, section_students);
  populate_rooms(*this, rooms);
  populate_timestamps(*this, exams);
  populate_feasible_slots(*this, exams);
  populate_feasible_rooms(*this, exams, room_ids);
  populate_capacity_pools(*this);
}

auto ProblemData::sections_of_exam(int exam) const noexcept -> std::ranges::iota_view<int, int> {
  assert(exam >= 0 && exam < num_exams);
  const int begin = exam_section_offsets[exam];
  const int end = exam_section_offsets[exam + 1];
  return std::views::iota(begin, end);
}

}  // namespace cetp
