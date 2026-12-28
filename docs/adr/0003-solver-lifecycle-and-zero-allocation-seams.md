# 0003. Preserve Solver Lifecycle Separation and Zero-Allocation Hot-Path Seams

- **Status**: accepted

## Decision

Within the C++ solver core (`solvers/src/`), we will preserve three deliberate internal seams rather than collapsing them for structural symmetry:

1. **Separate `SlotEvaluator`, `SlotState`, and `ConstructiveState` by lifecycle and allocation scope.**
   - `evaluation::SlotEvaluator` remains immutable and stateless per schedule so it can be constructed once, shared read-only across `N` OpenMP threads in `AntColony`, and invoked standalone by `evaluate_schedule` / `diagnose_schedule` without allocating a `SlotState`.
   - `ConstructiveState` remains separate so its `O(E × S)` `proximity_delta_` cache is allocated only during DSATUR and ACO construction, never during trajectory improvement (`improve_slots`).

2. **Keep `NeighborhoodSampler` and `MoveScratch` separate from `SlotState`, and keep `NeighborhoodMove` borrowing `Span<const ExamTransition>`.**
   - `SlotState` does not own a `NeighborhoodSampler` or `MoveScratch` buffer.
   - `NeighborhoodSampler::sample` continues to return a borrowed `Span<const ExamTransition>` backed by the sampler's reusable scratch buffer rather than allocating an owning `Vector` per sample. Callers that must retain a move across subsequent samples (such as Tabu Search's reusable candidate buffer) explicitly copy into their own storage.

3. **Keep single-pass Stage-2 metric accumulation in `room_allocator.cpp`, verified in Debug against `room_diagnostics.cpp`.**
   - `SlotSolver::extract_solution` computes `extra_campuses` and `unused_capacity` directly in a single pass for Release builds, without invoking `diagnose_room_assignment` or allocating diagnostic matrices on the Release path.
   - CP-SAT's `opened_capacity_` objective intentionally includes `is_single_room` rooms as a tie-breaker to prefer smaller rooms, whereas reported `unused_capacity` excludes `is_single_room` sections.
   - Parity with `diagnose_room_assignment` is enforced via `#ifndef NDEBUG` assertions run in CI Debug builds.

## Rationale

Static architectural scans naturally flag these three seams as "shallow" or "leaking" (`SlotScheduleStateView`, `friend class SlotState` on `MoveScratch`, borrowed `Span` lifetimes, and mirrored Stage-2 metric rules). However, each seam reflects a concrete memory or hot-path invariant:

- Merging `SlotEvaluator`, `SlotState`, and `ConstructiveState` either duplicates evaluator data across `N` ants or forces `improve_slots` and `evaluate_schedule` to allocate unused `O(E × S)` matrices or full mutable state.
- Pure ACO and DSATUR maintain `N` `SlotState` instances with `0` `NeighborhoodSampler` instances, while memetic ACO maintains `N` `SlotState` instances with `1` `TrajectoryIntensifier` (lazily owning `1` `NeighborhoodSampler`). Folding `MoveScratch` into `SlotState` wastes `N×` scratch memory, and returning an owning `Vector` from `sample()` would introduce millions of heap allocations per second inside the SA, GD, LAHC, LS, and Tabu Search inner loops.
- Re-routing Release Stage-2 extraction through `diagnose_room_assignment` would add unnecessary diagnostic matrix allocations on the Release path, while the existing `#ifndef NDEBUG` cross-check already guarantees 100% agreement between the two implementations on every Debug test run.

## Consequences

- Future architecture reviews should not propose merging `SlotEvaluator` / `SlotState` / `ConstructiveState`, embedding `NeighborhoodSampler` / `MoveScratch` into `SlotState`, replacing borrowed `Span<const ExamTransition>` moves with per-sample heap allocations, or calling `diagnose_room_assignment` on the Release path of `room_allocator.cpp` unless benchmarked evidence shows the memory and hot-loop overhead is negligible.
- Any change to Stage-2 `extra_campuses` or `unused_capacity` semantics (including `is_single_room` rules) must update both `room_allocator.cpp` and `room_diagnostics.cpp`; CI Debug builds (`#ifndef NDEBUG`) serve as the automated parity gate.
