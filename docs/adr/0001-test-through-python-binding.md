# 0001. Test C++ Solvers Exclusively Through Python Bindings

- **Status**: accepted

## Decision

We will test the C++ solver library exclusively through its `nanobind` Python bindings using `pytest`, rather than splitting out a separate `cetp_core` CMake target and maintaining a parallel native C++ test suite (`CTest`).

## Rationale

The Python package (`solvers` and the upcoming `app`) is the only consumer of the C++ code; maintaining a second C++ test adapter would complicate `CMakeLists.txt` and cross-platform CI (`macOS`, `Ubuntu`, `Windows` under `COMPILE_WARNING_AS_ERROR ON`) without representing a second production consumer. Running `pytest` against CI `Debug` builds already enforces all C++ `assert` invariants, while exposing solver entry points (`construct_slots`, `evaluate_schedule`, `LocalSearch.weight_kempe`) to Python ensures every C++ mechanism is exercised and covered by `pytest` without bloating the binding surface with internal state wrappers.

## Consequences

- Any new internal C++ heuristic or move operator must either be wired into an exposed solver or explicitly bound to Python so it does not sit untested at 0% coverage.
- Future architecture reviews should not propose splitting `cetp_core` + `CTest` unless a separate C++ consumer (such as a native CLI) is introduced.
