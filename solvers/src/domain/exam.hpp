#pragma once

#include <cstdint>
#include <string>

#include "utils/vector.hpp"

namespace cetp {

/**
 * Represents a section/class of a course exam.
 * Each section owns its student roster and room eligibility. All sections of the same Exam are
 * scheduled in the same time slot.
 */
class ExamSection {
public:
  ExamSection(std::string code, Vector<std::string> students, Vector<std::string> feasible_rooms);

  [[nodiscard]] auto code() const noexcept -> const std::string& { return code_; }
  [[nodiscard]] auto students() const noexcept -> const Vector<std::string>& { return students_; }
  [[nodiscard]] auto feasible_rooms() const noexcept -> const Vector<std::string>& {
    return feasible_rooms_;
  }

private:
  std::string code_;
  Vector<std::string> students_;
  Vector<std::string> feasible_rooms_;
};  // class ExamSection

/**
 * Represents an exam entity in the Examination Timetabling Problem.
 * An Exam may consist of multiple sections/classes scheduled in the same time slot. The Exam
 * defines feasible timestamps, while each section defines its own feasible rooms.
 */
class Exam {
public:
  Exam(
      std::string code,
      int credits,
      Vector<ExamSection> sections,
      Vector<int64_t> feasible_timestamps
  );

  [[nodiscard]] auto code() const noexcept -> const std::string& { return code_; }
  [[nodiscard]] auto credits() const noexcept -> int { return credits_; }
  [[nodiscard]] auto student_count() const noexcept -> int { return student_count_; }
  [[nodiscard]] auto sections() const noexcept -> const Vector<ExamSection>& { return sections_; }
  [[nodiscard]] auto feasible_timestamps() const noexcept -> const Vector<int64_t>& {
    return feasible_timestamps_;
  }

private:
  // --- Heuristic Weights & Metadata ---
  std::string code_;
  int credits_ = 0;
  int student_count_ = 0;

  // --- Core Operational Constraints ---
  Vector<ExamSection> sections_;
  Vector<int64_t> feasible_timestamps_;
};  // class Exam

}  // namespace cetp
