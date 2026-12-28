#pragma once

#include <cmath>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/nb_defs.h>
#include <nanobind/stl/detail/nb_list.h>
#include <nanobind/stl/string.h>

#include "utils/span.hpp"
#include "utils/vector.hpp"

NAMESPACE_BEGIN(NB_NAMESPACE)
NAMESPACE_BEGIN(detail)

/** Converts Python sequences/lists directly to and from `Vector` (avoid `std::vector`). */
template <typename Type, typename Allocator>
struct type_caster<cetp::Vector<Type, Allocator>>
    : list_caster<cetp::Vector<Type, Allocator>, Type> {};

/** Converts read-only `Span<const Type>` views directly to Python `list[Type]`. */
template <typename Type>
struct type_caster<cetp::Span<const Type>> : list_caster<cetp::Span<const Type>, Type> {};

NAMESPACE_END(detail)
NAMESPACE_END(NB_NAMESPACE)

namespace cetp::bindings {

namespace nb = nanobind;

[[nodiscard]] inline auto to_python_double(double value, bool json_safe) -> nb::object {
  if (json_safe && !std::isfinite(value)) {
    return nb::none();
  }
  return nb::cast(value);
}

[[nodiscard]] inline auto format_repr(const char* class_name, const nb::dict& fields)
    -> std::string {
  std::string output = class_name;
  output += '(';
  for (bool first = true; const auto& [key, value] : fields) {
    if (!first) {
      output += ", ";
    }
    first = false;
    output += nb::str(key).c_str();
    output += '=';
    output += nb::repr(value).c_str();
  }
  output += ')';
  return output;
}

template <typename Type>
void bind_equality(nb::class_<Type>& bound) {
  bound.def(
      "__eq__",
      [](const Type& self, const Type& other) -> bool { return self == other; },
      nb::is_operator()
  );
}

template <typename Result, typename FieldsFunction>
void bind_result_serialization(
    nb::class_<Result>& bound,
    const char* name,
    FieldsFunction fields_function
) {
  bind_equality(bound);
  bound
      .def(
          "__repr__",
          [name, fields_function](const Result& self) -> std::string {
            return format_repr(name, fields_function(self, false));
          }
      )
      .def("to_dict", [fields_function](const Result& self) -> nb::dict {
        return fields_function(self, true);
      });
}

template <typename Params, typename ToDict>
auto bind_params_class(nb::module_& module, const char* name, ToDict to_dict)
    -> nb::class_<Params> {
  auto bound = nb::class_<Params>(module, name);
  bound.def(
           "__copy__", [](const Params& self) -> Params { return self; }
  ).def("__deepcopy__", [](const Params& self, const nb::object&) -> Params { return self; });
  bind_equality(bound);
  bound.def("to_dict", to_dict).def("__repr__", [name, to_dict](const Params& self) -> std::string {
    return format_repr(name, to_dict(self));
  });
  return bound;
}

}  // namespace cetp::bindings
