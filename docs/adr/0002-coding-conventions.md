# 0002. Descriptive Unabbreviated Naming, C++20/23 Style, and Zero-Warning `clangd` Discipline

- **Status**: accepted

## Decision

All C++ and Python code must use clear, unabbreviated identifiers (for example, `index` instead of `idx`, `iteration` instead of `it`/`iter`, `elapsed_seconds` instead of `el`, `penalty` instead of `pen`, `callback` instead of `cb`, `history` instead of `hist`, `point` instead of `pt`, `eligible_slots` instead of `out`), keeping only established domain acronyms (`aco`, `cetp`) consistent.

For explicit 64-bit signed integers in C++, use `int64_t` (from `<cstdint>`) instead of `long long`.

For standard numeric limits and floating-point infinity in C++, prefer `I32_MAX`, `I32_MIN`, `I64_MAX`, `I64_MIN`, and `INF` (from `"utils/limits.hpp"`) over `std::numeric_limits<...>::max()` or `std::numeric_limits<...>::infinity()`, which add visual noise and reduce readability.

For explicit scalar numeric conversions in C++ (such as `int`, `double`, `std::size_t`), prefer functional-style casts (`int(value)`, `double(value)`) over `static_cast<int>(value)` or `static_cast<double>(value)`. Reserve `static_cast` for non-trivial or non-scalar conversions (such as enum, pointer, or multi-word type conversions where functional notation is invalid or unclear).

Within `solvers/src/`, all utilities in `solvers/src/utils/` live in `namespace cetp`, and solver and domain code must prefer internal utilities and containers from `solvers/src/utils/` (`Vector`, `Span`, `Matrix`, `JaggedArray`, `CsrMatrix`, `AvailableSet`, `enumerate`, `make_random_engine`, `random_int`, `random_int_inclusive`, `random_double`) over raw STL equivalents (`std::vector`, `std::span`, `std::views::enumerate`, `std::uniform_int_distribution`, `std::uniform_real_distribution`). In particular, use `cetp::enumerate` with `const auto [index, item]` rather than `std::views::enumerate` so index values remain `int` and do not trigger `-Wconversion` warnings against 32-bit solver IDs. When a new general-purpose primitive is needed (such as inclusive integer sampling), extend `solvers/src/utils/` rather than bypassing it with direct STL calls.

Always use explicit trailing return types on C++ functions and lambdas (`-> ReturnType`, or `-> auto` when deduced; never omit `->` on lambdas). Rely on C++20 aggregate CTAD directly instead of adding redundant C++17 deduction guides (for example, `Overloaded` for `std::visit`).

Prefer member functions for comparison operators (`auto operator==(const T&) const [noexcept] -> bool = default;`, `operator<=>`) and unary operators (`operator-() const`), reserving `friend` for binary arithmetic operators (`SlotLoad::operator+`/`-`) and template containers with converting constructors (`Vector`). Omit trailing `// class ...` and `// struct ...` closing comments; keep `}  // namespace ...` comments (auto-maintained by `FixNamespaceComments: true` in `solvers/.clang-format`).

Keep control-flow, monadic `std::optional`, and `std::ranges` usage strictly readable and single-pass:

- Avoid multi-line `if (init; cond)` statements; declare the variable above `if` when the initializer wraps or obscures the condition.
- Use `std::optional::transform` / `value_or` only for pure value projections (for example, `make_slot_result` and `sample_kempe_move`). Keep flat early-return guards (`if (!opt.has_value()) { return std::nullopt; }`) when the non-empty branch performs multi-line stateful mutations (such as updating scratch buffers like `transitions_` in `neighborhood.cpp`).
- **Ranges vs. plain `for` decision rule:** Prefer `std::ranges` / `std::views` over a plain `for` loop only when the pipeline (1) stays single-pass, (2) removes real boilerplate or error-prone loop state, and (3) formats cleanly and reads faster than the `for` loop; otherwise keep `for`.
  - **Use ranges for:**
    - `std::ranges::*` algorithms (especially with projections): `sort`, `adjacent_find`, `binary_search`, `all_of`, `count_if`, `min_element`, and `fold_left` directly on an existing numeric range (without wrapping a `transform`).
    - Views that eliminate error-prone state: `std::views::chunk_by` (replacing `while (end < n && ...)` grouping), `cetp::enumerate` (replacing manual `index` counters), and single-stage `std::views::filter` consumed directly in `for` or `min_element`.
    - Single-stage `std::views::transform` over a `sized_range` fed into `assign_range`, `from_range`, or `append_row` (single-pass, single allocation, removing `reserve`/`push_back` or `append`/`finish_row` boilerplate).
  - **Keep plain `for` when any of these traps apply:**
    - **Two-pass trap:** Never pass a non-sized `forward_range` (especially `std::views::filter`) to `assign_range` or `from_range`; `std::vector` measures `std::ranges::distance` in pass 1 and copies in pass 2.
    - **Losing `sized_range` when materializing into `Vector`:** Avoid `std::views::join` (even 1-level, and especially nested `join`) to build a `Vector`; `for` + `append_range` reads linearly and bulk-copies each subrange.
    - **Reducers paired with `views::transform`:** Avoid `std::ranges::fold_left` / `min` / `max` wrapped around a `std::views::transform` lambda (often longer than a 3-line `for` loop, risks `!empty()` UB on `min`/`max`, and harder to scan) and avoid multi-stage chains (`transform | transform`).
    - **Formatting or coupling overhead:** Keep `for` when `clang-format` pushes lambdas far right, when a pipeline hardcodes concrete container member pointers such as `&Vector<T>::size`, or when a single small loop would pull `#include <ranges>` into an entire file.

Avoid C++23 features missing from CI compilers — specifically `std::views::zip` (absent in AppleClang libc++) and `deducing this` (absent in Ubuntu 24.04's GCC 13.3).

Every C++ header and source file under `solvers/src/` must build under `COMPILE_WARNING_AS_ERROR ON`, format per `solvers/.clang-format`, and pass `solvers/.clangd` with zero diagnostics (`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast -Wnon-virtual-dtor -Wuninitialized -Werror`, strict `UnusedIncludes`/`MissingIncludes`, and all enabled `clang-tidy` checks in `solvers/.clangd`, including `bugprone-easily-swappable-parameters`).

## Rationale

`solvers/.clangd` enforces strict compiler warnings, include hygiene, and `clang-tidy` rules as the project's continuous static-analysis gate. Centralizing containers, `int`-indexed enumeration, RNG setup, and sampling helpers inside `solvers/src/utils/` avoids duplicating subtle boundary/overflow handling (such as half-open vs. inclusive random ranges or signed index casts) across algorithms. Grouping 3+ adjacent same/convertible parameters into small named structs, deriving Python binding defaults from default-constructed C++ parameter objects instead of repeating literals, and banning ad-hoc variable abbreviations keep the solver core readable and noise-free for both thesis development and future Python integration (with narrow `NOLINT` annotations reserved strictly for unavoidable aggregate/binding seams).

The `std::ranges`, `std::optional`, and operator rules prevent superficial "modernization" refactors that trade direct readability, debug-build performance, or cross-compiler CI compatibility for denser template expressions or stateful lambdas.

## Consequences

- `compile_commands.json` in `solvers/build` (used by `.vscode/settings.json` for `clangd`) and `solvers/build-ci` must be kept up to date after CMake or file-layout changes.
- Every C++ change must be checked for zero `clangd` LSP diagnostics across `solvers/src/` in addition to compiling cleanly and passing `pytest`.
- New C++ solver code uses `solvers/src/utils/` primitives by default and adds reusable helpers there whenever shared semantics (like inclusive sampling) are required.
- Future readability reviews should not propose `std::views::zip`, `deducing this`, `std::views::enumerate`, C++17 deduction guides on aggregates, multi-line `if (init; cond)`, `std::optional::transform` with multi-line stateful mutations, `// class`/`// struct` closing comments, non-sized views passed to `assign_range`/`from_range`, `std::views::join` materialized into `Vector`, `fold_left`/`ranges::min`/`ranges::max` wrapped around `views::transform` lambdas, multi-stage range pipelines, or ranges rewrites whose formatting/`#include <ranges>`/concrete-type coupling hurts clarity.
