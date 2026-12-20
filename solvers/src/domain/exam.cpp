#include "domain/exam.hpp"

#include <algorithm>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

#include "domain/types.hpp"
#include "utils/exception.hpp"
#include "utils/vector.hpp"

namespace cetp {
namespace {

void sort_and_validate_unique_strings(
    std::string_view section_code,
    Vector<std::string>& values,
    std::string_view field_name
) {
  if (values.empty()) {
    throw invalid_argument("Section '{}': {} must not be empty", section_code, field_name);
  }
  std::ranges::sort(values);
  if (values.front().empty()) {
    throw invalid_argument(
        "Section '{}': {} must not contain empty values", section_code, field_name
    );
  }
  if (const auto duplicate = std::ranges::adjacent_find(values); duplicate != values.end()) {
    throw invalid_argument(
        "Section '{}': {} must be unique (duplicate: '{}')", section_code, field_name, *duplicate
    );
  }
}

auto sort_and_validate_sections(std::string_view exam_code, Vector<ExamSection>& sections) -> int {
  if (sections.empty()) {
    throw invalid_argument("Exam '{}': sections must not be empty", exam_code);
  }
  std::ranges::sort(sections, {}, &ExamSection::code);
  if (const auto duplicate = std::ranges::adjacent_find(sections, {}, &ExamSection::code);
      duplicate != sections.end()) {
    throw invalid_argument("Exam '{}': duplicate section code '{}'", exam_code, duplicate->code());
  }
  int student_count = 0;
  for (const ExamSection& section : sections) {
    student_count += section.students().size();
  }
  struct StudentSection {
    std::string_view student;  // NOLINT(*-non-private-*)
    std::string_view section;  // NOLINT(*-non-private-*)
    auto operator<=>(const StudentSection&) const = default;
  };
  Vector<StudentSection> student_sections;
  student_sections.reserve(student_count);
  for (const ExamSection& section : sections) {
    for (std::string_view student : section.students()) {
      student_sections.push_back({.student = student, .section = section.code()});
    }
  }
  std::ranges::sort(student_sections);
  if (const auto duplicate =
          std::ranges::adjacent_find(student_sections, {}, &StudentSection::student);
      duplicate != student_sections.end()) {
    throw invalid_argument(
        "Exam '{}': student '{}' belongs to both sections '{}' and '{}'",
        exam_code,
        duplicate->student,
        duplicate->section,
        std::next(duplicate)->section
    );
  }
  return student_count;
}

void sort_and_validate_feasible_timestamps(
    std::string_view exam_code,
    Vector<Timestamp>& feasible_timestamps
) {
  if (feasible_timestamps.empty()) {
    throw invalid_argument("Exam '{}': feasible_timestamps must not be empty", exam_code);
  }
  std::ranges::sort(feasible_timestamps);
  if (const auto duplicate = std::ranges::adjacent_find(feasible_timestamps);
      duplicate != feasible_timestamps.end()) {
    throw invalid_argument(
        "Exam '{}': feasible_timestamps must have unique values (duplicate: {})",
        exam_code,
        *duplicate
    );
  }
}

}  // namespace

ExamSection::ExamSection(
    std::string code,
    Vector<std::string> students,
    Vector<std::string> feasible_rooms,
    bool single_room
)
    : code_(std::move(code)),
      students_(std::move(students)),
      feasible_rooms_(std::move(feasible_rooms)),
      single_room_(single_room) {
  if (code_.empty()) {
    throw invalid_argument("Section code must not be empty");
  }
  sort_and_validate_unique_strings(code_, students_, "students");
  sort_and_validate_unique_strings(code_, feasible_rooms_, "feasible_rooms");
}

Exam::Exam(
    std::string code,
    int credits,
    Vector<ExamSection> sections,
    Vector<Timestamp> feasible_timestamps
)
    : code_(std::move(code)),
      credits_(credits),
      sections_(std::move(sections)),
      feasible_timestamps_(std::move(feasible_timestamps)) {
  if (code_.empty()) {
    throw invalid_argument("Exam code must not be empty");
  }
  if (credits_ <= 0) {
    throw invalid_argument("Exam '{}': credits must be positive (got: {})", code_, credits_);
  }
  student_count_ = sort_and_validate_sections(code_, sections_);
  sort_and_validate_feasible_timestamps(code_, feasible_timestamps_);
}

}  // namespace cetp
