# 0002. Descriptive Unabbreviated Naming and Zero-Warning `clangd` Discipline

- **Status**: accepted

## Decision

All C++ and Python code must use clear, unabbreviated identifiers (for example, `index` instead of `idx`, `iteration` instead of `it`/`iter`, `elapsed_seconds` instead of `el`, `penalty` instead of `pen`, `callback` instead of `cb`, `history` instead of `hist`, `point` instead of `pt`, `feasible_slots` instead of `out`), keeping only established domain acronyms (`aco`, `cetp`) and existing public Python parameter names/suffixes (such as `temp`) consistent.

For explicit 64-bit signed integers in C++, use `int64_t` (from `<cstdint>`) instead of `long long`.

For standard numeric limits and floating-point infinity in C++, prefer `I32_MAX`, `I32_MIN`, `I64_MAX`, `I64_MIN`, and `INF` (from `"utils/limits.hpp"`) over `std::numeric_limits<...>::max()` or `std::numeric_limits<...>::infinity()`, which add visual noise and reduce readability.

For explicit scalar numeric conversions in C++ (such as `int`, `double`, `std::size_t`), prefer functional-style casts (`int(value)`, `double(value)`) over `static_cast<int>(value)` or `static_cast<double>(value)`. Reserve `static_cast` for non-trivial or non-scalar conversions (such as enum, pointer, or multi-word type conversions where functional notation is invalid or unclear).

Within `solvers/src/`, all utilities in `solvers/src/utils/` live in `namespace cetp`, and solver and domain code must prefer internal utilities and containers from `solvers/src/utils/` (`Vector`, `Span`, `Matrix`, `JaggedArray`, `CsrMatrix`, `AvailableSet`, `make_random_engine`, `random_int`, `random_int_inclusive`, `random_double`) over raw STL equivalents (`std::vector`, `std::span`, `std::uniform_int_distribution`, `std::uniform_real_distribution`). When a new general-purpose primitive is needed (such as inclusive integer sampling), extend `solvers/src/utils/` rather than bypassing it with direct STL calls.

Every C++ header and source file under `solvers/src/` must build under `COMPILE_WARNING_AS_ERROR ON`, format per `solvers/.clang-format`, and pass `solvers/.clangd` with zero diagnostics (`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast -Wnon-virtual-dtor -Wuninitialized -Werror`, strict `UnusedIncludes`/`MissingIncludes`, and all enabled `clang-tidy` checks including `bugprone-easily-swappable-parameters` and `cppcoreguidelines-avoid-magic-numbers`).

## Rationale

`solvers/.clangd` enforces strict compiler warnings, include hygiene, and `clang-tidy` rules as the project's continuous static-analysis gate. Centralizing containers, RNG setup, and sampling helpers inside `solvers/src/utils/` avoids duplicating subtle boundary/overflow handling (such as half-open vs. inclusive random ranges or signed index casts) across algorithms. Grouping 3+ adjacent same/convertible parameters into small named structs, deriving Python binding defaults from default-constructed C++ parameter objects instead of repeating literals, and banning ad-hoc variable abbreviations keep the solver core readable and noise-free for both thesis development and future Python integration (with narrow `NOLINT` annotations reserved strictly for unavoidable aggregate/binding seams).

## Consequences

- `compile_commands.json` in `solvers/build` (used by `.vscode/settings.json` for `clangd`) and `solvers/build-ci` must be kept up to date after CMake or file-layout changes.
- Every C++ change must be checked for zero `clangd` LSP diagnostics across `solvers/src/` in addition to compiling cleanly and passing `pytest`.
- New C++ solver code uses `solvers/src/utils/` primitives by default and adds reusable helpers there whenever shared semantics (like inclusive sampling) are required.
