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

template <typename Table>
auto bind_problem_table(nb::handle scope, const char* name) -> nb::class_<Table> {
  auto bound = nb::class_<Table>(scope, name);
  bound.def_prop_ro("count", &Table::count).def("__len__", &Table::count);
  return bound;
}

}  // namespace

void bind_domain(nb::module_& module) {
  nb::class_<ExamSection>(module, "ExamSection")
      .def(
          nb::init<std::string, Vector<std::string>, Vector<std::string>, bool>(),
          "code"_a,
          "students"_a,
          "eligible_rooms"_a,
          "is_single_room"_a = false
      )
      .def_prop_ro("code", &ExamSection::code)
      .def_prop_ro("students", &ExamSection::students)
      .def_prop_ro("eligible_rooms", &ExamSection::eligible_rooms)
      .def_prop_ro("is_single_room", &ExamSection::is_single_room);

  nb::class_<Exam>(module, "Exam")
      .def(
          nb::init<std::string, int, Vector<ExamSection>, Vector<Timestamp>>(),
          "code"_a,
          "credits"_a,
          "sections"_a,
          "eligible_timestamps"_a
      )
      .def_prop_ro("code", &Exam::code)
      .def_prop_ro("credits", &Exam::credits)
      .def_prop_ro("student_count", &Exam::student_count)
      .def_prop_ro("sections", &Exam::sections)
      .def_prop_ro("eligible_timestamps", &Exam::eligible_timestamps);

  nb::class_<Room>(module, "Room")
      .def(
          nb::init<std::string, int, std::string>(), "code"_a, "capacity"_a, "campus"_a = "default"
      )
      .def_prop_ro("code", &Room::code)
      .def_prop_ro("capacity", &Room::capacity)
      .def_prop_ro("campus", &Room::campus);

  auto problem_class = nb::class_<ProblemData>(module, "ProblemData");
  problem_class.def(
      nb::init<const Vector<Exam>&, const Vector<Room>&>(),
      "exams"_a,
      "rooms"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );
  bind_problem_table<ProblemData::Exams>(problem_class, "Exams")
      .def_ro("codes", &ProblemData::Exams::codes);

  bind_problem_table<ProblemData::Sections>(problem_class, "Sections")
      .def_ro("codes", &ProblemData::Sections::codes)
      .def_ro("exam_ids", &ProblemData::Sections::exam_ids);

  bind_problem_table<ProblemData::Rooms>(problem_class, "Rooms")
      .def_ro("codes", &ProblemData::Rooms::codes)
      .def_ro("total_capacity", &ProblemData::Rooms::total_capacity);

  bind_problem_table<ProblemData::Campuses>(problem_class, "Campuses")
      .def_ro("names", &ProblemData::Campuses::names);

  bind_problem_table<ProblemData::Slots>(problem_class, "Slots")
      .def_ro("timestamps", &ProblemData::Slots::timestamps);

  bind_problem_table<ProblemData::Students>(problem_class, "Students")
      .def_ro("codes", &ProblemData::Students::codes)
      .def_ro("total_enrollments", &ProblemData::Students::total_enrollments);

  bind_problem_table<ProblemData::RoomPools>(problem_class, "RoomPools");

  problem_class.def_ro("exams", &ProblemData::exams)
      .def_ro("sections", &ProblemData::sections)
      .def_ro("rooms", &ProblemData::rooms)
      .def_ro("campuses", &ProblemData::campuses)
      .def_ro("slots", &ProblemData::slots)
      .def_ro("students", &ProblemData::students)
      .def_ro("room_pools", &ProblemData::room_pools);

  module.def(
      "validate_schedule",
      [](const ProblemData& problem, const Schedule& schedule) -> void {
        validate_and_build_slot_loads(problem, schedule);
      },
      "problem"_a,
      "schedule"_a,
      nb::call_guard<nb::gil_scoped_release>()
  );
}

}  // namespace cetp::bindings
