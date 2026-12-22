# 0004. Enforce a Strict Acyclic Layered Dependency Tree in `solvers/src/`

- **Status**: accepted

## Decision

The C++ solver core (`solvers/src/`) follows a relaxed, strictly acyclic layered tree (Tier 0 → Tier 6) where higher tiers may include lower tiers directly, but lower tiers never depend upward and independent siblings never include one another:

```text
Tier 0: utils/                       (generic containers, RNG, exceptions, validation helpers)
Tier 1: domain/                      (types, Exam, Room, room_pool, ProblemData,
                                      schedule_validation)
Tier 2: evaluation/  |  rooms/       (independent siblings; depend only on Tier 0–1;
                                      evaluation: params, slot_evaluator, schedule_diagnostics)
Tier 3: slots/core/                  (SlotState, SearchBudget, SearchRun, SlotResult,
                                      Tolerance, ReservoirMinSelector)
Tier 4: slots/constructive/          (4a.1 common/ → 4a.2 dsatur/)
      | slots/trajectory/            (4b.1 common/ → 4b.2 {great_deluge,late_acceptance,
                                      local_search,simulated_annealing,tabu_search}/ →
                                      4b.3 params.hpp, trajectory_improver, trajectory_intensifier)
Tier 5: slots/aco/                   (memetic orchestrator composing Tier 4a + Tier 4b)
Tier 6: bindings/                    (nanobind adapters: module, domain, evaluation, rooms, slots)
```

Three hard structural rules apply:

1. **No upward edges or directory cycles.** Child subdirectories never include parent headers; shared helpers sit in a dedicated lower `common/` directory (such as `slots/constructive/common/` and `slots/trajectory/common/`).
2. **No cross-sibling edges between independent branches.** `evaluation/` and `rooms/` never include each other; `slots/constructive/` and `slots/trajectory/` never include each other; the 5 trajectory algorithm subdirectories never include each other.
3. **Pure configuration headers stay free of heavy runtime headers.** `slots/trajectory/params.hpp` declares `TrajectoryParams` and stopping validators without pulling `ProblemData`, `SlotEvaluator`, `SlotState`, or `NeighborhoodSampler`. In-place intensification lives in `slots/trajectory/trajectory_intensifier.hpp` (`TrajectoryIntensifier`), separated from the public `improve_slots` facade in `slots/trajectory/trajectory_improver.hpp`.

## Rationale

- Keeping room-pool value types (`SlotLoad`, `CapacityLimit`, `PoolDemand`, `PoolLoadDelta`) in `domain/room_pool.hpp` keeps `domain/problem_data.hpp` focused on `ProblemData` and prevents hard Stage-1 feasibility checks (`SlotState`, `MoveScratch`) from pulling Room Pool delta types out of the soft objective module (`evaluation/`).
- Isolating `single_sample_loop.hpp`, `iteration_trajectory_params.hpp`, `move_probabilities.hpp`, and `neighborhood.{hpp,cpp}` in `slots/trajectory/common/` breaks the directory cycle inside `slots/trajectory/` and keeps `slots/core/` free of trajectory-only machinery.
- Elevating `slots/aco/` to Tier 5 reflects its role as a hybrid memetic orchestrator above both constructive search and trajectory improvement, eliminating horizontal coupling from `slots/constructive/` to `slots/trajectory/`.
- Splitting `bindings/` into per-tier translation units respects `solvers/.clangd` (`MissingIncludes: Strict`, `UnusedIncludes: Strict`) without umbrella-header pragma hacks and reduces incremental rebuild cost.

## Consequences

- Tier 6 (`bindings/`) may call directly into Tiers 1–5 without routing through trivial pass-through facades.
- New hybrid/memetic metaheuristics belong at Tier 5 alongside `slots/aco/`.
- New trajectory algorithms add a sibling subdirectory under Tier 4b.2 and register in Tier 4b.3 (`params.hpp`, `trajectory_improver.cpp`) and `bindings/slots_bindings.cpp`.
- Architecture checks and future refactors should preserve zero directory cycles, zero upward edges, zero cross-sibling edges, and lightweight `params.hpp` headers.
