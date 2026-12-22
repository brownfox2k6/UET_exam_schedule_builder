#include <nanobind/nanobind.h>

#include "bindings/register.hpp"

NB_MODULE(cetp_solvers, module) {
  module.doc() =
      "Some metaheuristic approaches for the Capacitated Examination Timetabling Problem (CETP).";
  cetp::bindings::bind_domain(module);
  cetp::bindings::bind_evaluation(module);
  cetp::bindings::bind_rooms(module);
  cetp::bindings::bind_slots(module);
}
