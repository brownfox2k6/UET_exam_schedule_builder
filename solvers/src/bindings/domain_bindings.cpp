#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "bindings/common.hpp"  // IWYU pragma: keep
#include "bindings/register.hpp"
#include "domain/exam.hpp"
#include "domain/problem_data.hpp"
#include "domain/room.hpp"
#include "domain/schedule_validation.hpp"
#include "domain/types.hpp"
#include "utils/vector.hpp"

namespace cetp::bindings {
namespace {

using nb::literals::operator""_a;

}  // namespace

void bind_domain(nb::module_& module) {
  auto exam_section = nb::class_<ExamSection>(module, "ExamSection");
  exam_section.def(
      nb::init<std::string, Vector<std::string>, Vector<std::string>, bool>(),
      "code"_a,
      "students"_a,
      "feasible_rooms"_a,
      "single_room"_a = false
  );
  exam_section.def_prop_ro("code", &ExamSection::code);
  exam_section.def_prop_ro("students", &ExamSection::students);
  exam_section.def_prop_ro("feasible_rooms", &ExamSection::feasible_rooms);
  exam_section.def_prop_ro("single_room", &ExamSection::single_room);

  auto exam = nb::class_<Exam>(module, "Exam");
  exam.def(
      nb::init<std::string, int, Vector<ExamSection>, Vector<Timestamp>>(),
      "code"_a,
      "credits"_a,
      "sections"_a,
      "feasible_timestamps"_a
  );
  exam.def_prop_ro("code", &Exam::code);
  exam.def_prop_ro("credits", &Exam::credits);
  exam.def_prop_ro("student_count", &Exam::student_count);
  exam.def_prop_ro("sections", &Exam::sections);
  exam.def_prop_ro("feasible_timestamps", &Exam::feasible_timestamps);

  auto room = nb::class_<Room>(module, "Room");
  room.def(
      nb::init<std::string, int, std::string>(), "code"_a, "capacity"_a, "campus"_a = "default"
  );
  room.def_prop_ro("code", &Room::code);
  room.def_prop_ro("capacity", &Room::capacity);
  room.def_prop_ro("campus", &Room::campus);

  auto problem = nb::class_<ProblemData>(module, "ProblemData");
  problem.def(
      nb::init<const Vector<Exam>&, const Vector<Room>&>(),
      "exams"_a,
      "rooms"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );
  problem.def_ro("num_exams", &ProblemData::num_exams);
  problem.def_ro("num_slots", &ProblemData::num_slots);
  problem.def_ro("num_rooms", &ProblemData::num_rooms);
  problem.def_ro("num_campuses", &ProblemData::num_campuses);
  problem.def_ro("num_room_pools", &ProblemData::num_room_pools);
  problem.def_ro("num_sections", &ProblemData::num_sections);
  problem.def_ro("num_students", &ProblemData::num_students);
  problem.def_ro("num_enrollments", &ProblemData::num_enrollments);
  problem.def_ro("total_room_capacity", &ProblemData::total_room_capacity);
  problem.def_ro("exam_codes", &ProblemData::exam_codes);
  problem.def_ro("section_codes", &ProblemData::section_codes);
  problem.def_ro("room_codes", &ProblemData::room_codes);
  problem.def_ro("campus_names", &ProblemData::campus_names);
  problem.def_ro("student_codes", &ProblemData::student_codes);
  problem.def_ro("slot_timestamps", &ProblemData::slot_timestamps);
  problem.def_ro("section_to_exam", &ProblemData::section_to_exam);

  module.def(
      "validate_schedule",
      [](const ProblemData& problem_data, const Schedule& schedule) -> void {
        (void)validate_schedule(problem_data, schedule);
      },
      "problem"_a,
      "schedule"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );
}

}  // namespace cetp::bindings
