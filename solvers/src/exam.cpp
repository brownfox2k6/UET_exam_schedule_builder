#include "exam.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "utils/vector.hpp"

namespace cetp {
namespace {

void validate_code(std::string_view code, std::string_view message) {
  if (code.empty()) {
    throw std::invalid_argument(std::format("{} must not be empty", message));
  }
}

struct StringListRules {
  std::string_view field_name;
  std::string_view item_label;
  bool quote_duplicate = false;
};

void sort_and_validate_unique_strings(
    std::string_view section_code,
    Vector<std::string>& values,
    StringListRules rules
) {
  if (values.empty()) {
    throw std::invalid_argument(
        std::format("Section '{}': {} must not be empty", section_code, rules.field_name)
    );
  }
  std::ranges::sort(values);
  if (values.front().empty()) {
    throw std::invalid_argument(
        std::format(
            "Section '{}': {} must have nonempty {}",
            section_code,
            rules.field_name,
            rules.item_label
        )
    );
  }
  const auto duplicate = std::ranges::adjacent_find(values);
  if (duplicate != values.end()) {
    if (rules.quote_duplicate) {
      throw std::invalid_argument(
          std::format(
              "Section '{}': {} must have unique {} (duplicate: '{}')",
              section_code,
              rules.field_name,
              rules.item_label,
              *duplicate
          )
      );
    }
    throw std::invalid_argument(
        std::format(
            "Section '{}': {} must have unique {} (duplicate: {})",
            section_code,
            rules.field_name,
            rules.item_label,
            *duplicate
        )
    );
  }
}

void validate_credits(std::string_view exam_code, int credits) {
  if (credits <= 0) {
    throw std::invalid_argument(
        std::format("Exam '{}': credits must be positive (got: {})", exam_code, credits)
    );
  }
}

auto sort_and_validate_sections(std::string_view exam_code, Vector<ExamSection>& sections) -> int {
  if (sections.empty()) {
    throw std::invalid_argument(std::format("Exam '{}': sections must not be empty", exam_code));
  }
  std::ranges::sort(sections, {}, &ExamSection::code);
  const auto duplicate_section = std::ranges::adjacent_find(sections, {}, &ExamSection::code);
  if (duplicate_section != sections.end()) {
    throw std::invalid_argument(
        std::format("Exam '{}': duplicate section code '{}'", exam_code, duplicate_section->code)
    );
  }

  int student_count = 0;
  for (const ExamSection& section : sections) {
    student_count += section.students.size();
  }

  struct StudentSection {
    std::string_view student;  // NOLINT(*-non-private-*)
    std::string_view section;  // NOLINT(*-non-private-*)
    auto operator<=>(const StudentSection&) const = default;
  };
  Vector<StudentSection> student_sections;
  student_sections.reserve(student_count);
  for (const ExamSection& section : sections) {
    for (std::string_view student : section.students) {
      student_sections.emplace_back(student, section.code);
    }
  }
  std::ranges::sort(student_sections);
  const auto duplicate_student =
      std::ranges::adjacent_find(student_sections, {}, &StudentSection::student);
  if (duplicate_student != student_sections.end()) {
    throw std::invalid_argument(
        std::format(
            "Exam '{}': student '{}' belongs to both sections '{}' and '{}'",
            exam_code,
            duplicate_student->student,
            duplicate_student->section,
            (duplicate_student + 1)->section
        )
    );
  }

  return student_count;
}

void sort_and_validate_feasible_timestamps(
    std::string_view exam_code,
    Vector<int64_t>& feasible_timestamps
) {
  if (feasible_timestamps.empty()) {
    throw std::invalid_argument(
        std::format("Exam '{}': feasible_timestamps must not be empty", exam_code)
    );
  }
  std::ranges::sort(feasible_timestamps);
  const auto duplicate = std::ranges::adjacent_find(feasible_timestamps);
  if (duplicate != feasible_timestamps.end()) {
    throw std::invalid_argument(
        std::format(
            "Exam '{}': feasible_timestamps must have unique values (duplicate: {})",
            exam_code,
            *duplicate
        )
    );
  }
}

}  // namespace

ExamSection::ExamSection(
    std::string _code,
    Vector<std::string> _students,
    Vector<std::string> _feasible_rooms
)
    : code(std::move(_code)),
      students(std::move(_students)),
      feasible_rooms(std::move(_feasible_rooms)) {
  validate_code(code, "Section code");
  sort_and_validate_unique_strings(
      code,
      students,
      {.field_name = "students", .item_label = "IDs", .quote_duplicate = false}
  );
  sort_and_validate_unique_strings(
      code,
      feasible_rooms,
      {.field_name = "feasible_rooms", .item_label = "codes", .quote_duplicate = true}
  );
}

Exam::Exam(
    std::string _code,
    int _credits,
    Vector<ExamSection> _sections,
    Vector<int64_t> _feasible_timestamps
)
    : code(std::move(_code)),
      credits(_credits),
      sections(std::move(_sections)),
      feasible_timestamps(std::move(_feasible_timestamps)) {
  validate_code(code, "Exam code");
  validate_credits(code, credits);
  student_count = sort_and_validate_sections(code, sections);
  sort_and_validate_feasible_timestamps(code, feasible_timestamps);
}

}  // namespace cetp
