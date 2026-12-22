#pragma once

#include <nanobind/nanobind.h>

namespace cetp::bindings {

void bind_domain(nanobind::module_& module);
void bind_evaluation(nanobind::module_& module);
void bind_rooms(nanobind::module_& module);
void bind_slots(nanobind::module_& module);

}  // namespace cetp::bindings
