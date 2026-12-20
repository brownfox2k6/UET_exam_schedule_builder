#pragma once

#include <string>

#include "domain/types.hpp"
#include "utils/vector.hpp"

namespace cetp {

/**
 * Student cohort and eligible Rooms belonging to one Exam.
 * All Exam Sections of the same Exam share the exact same Time Slot,
 * and each Exam Section must be seated within a single Campus.
 */
class ExamSection {
public:
  ExamSection(
      std::string code,
      Vector<std::string> students,
      Vector<std::string> feasible_rooms,
      bool single_room = false
  );

  [[nodiscard]] auto code() const noexcept -> const std::string& { return code_; }
  [[nodiscard]] auto students() const noexcept -> const Vector<std::string>& { return students_; }
  [[nodiscard]] auto feasible_rooms() const noexcept -> const Vector<std::string>& {
    return feasible_rooms_;
  }
  [[nodiscard]] auto single_room() const noexcept -> bool { return single_room_; }

private:
  std::string code_;
  Vector<std::string> students_;
  Vector<std::string> feasible_rooms_;
  bool single_room_ = false;
};  // class ExamSection

/**
 * Atomic examination unit in the Examination Timetabling Problem.
 * An Exam groups one or more Exam Sections scheduled in the same eligible Time Slot,
 * while each Exam Section defines its own eligible Rooms.
 */
class Exam {
public:
  Exam(
      std::string code,
      int credits,
      Vector<ExamSection> sections,
      Vector<Timestamp> feasible_timestamps
  );

  [[nodiscard]] auto code() const noexcept -> const std::string& { return code_; }
  [[nodiscard]] auto credits() const noexcept -> int { return credits_; }
  [[nodiscard]] auto student_count() const noexcept -> int { return student_count_; }
  [[nodiscard]] auto sections() const noexcept -> const Vector<ExamSection>& { return sections_; }
  [[nodiscard]] auto feasible_timestamps() const noexcept -> const Vector<Timestamp>& {
    return feasible_timestamps_;
  }

private:
  // --- Heuristic Weights & Metadata ---
  std::string code_;
  int credits_ = 0;
  int student_count_ = 0;

  // --- Core Operational Constraints ---
  Vector<ExamSection> sections_;
  Vector<Timestamp> feasible_timestamps_;
};  // class Exam

}  // namespace cetp
