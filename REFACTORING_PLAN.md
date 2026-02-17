# Refactoring, Bug Fix, and Improvement Plan

## 1) Goal

Turn the current LBM cavity-flow prototype into a reliable, buildable, and verifiable engineering codebase while preserving numerical behavior.

Success criteria:
- Reproducible build for CPU and GPU paths.
- Critical correctness and memory bugs removed.
- Clear modular structure for maintainability.
- Automated checks for regression prevention.


## 2) Current Baseline (Observed)

### Functional strengths
- CPU and CUDA implementations exist for 2D D2Q9 cavity flow.
- Parameterized runs through `in_CPU.txt` and `in_GPU.txt`.
- Outputs velocity, density, vorticity, and centerline profiles.

### Key gaps and risks
1. Build reproducibility is missing:
   - No CMake/Make build entrypoint.
   - No CI workflow.
2. Immediate correctness/stability risks:
   - Missing math header use in CPU source (`pow`, `sqrt` usage without explicit include).
   - Invalid device memory free in GPU destructor (`cudaFree(rhoN)` instead of `cudaFree(d_rhoN)`).
   - CUDA kernels use 3D launch with redundant writes, increasing race/conflict risk.
3. Runtime robustness issues:
   - No max-iteration guard in convergence loops.
   - No parameter/file validation and no CUDA error checks.
4. Maintainability limitations:
   - Heavy raw pointer management and duplicated CPU/GPU logic.
   - Solver logic, I/O, and run control are tightly coupled.


## 3) Refactoring Principles

1. Correctness first, then structure, then performance.
2. Small, reviewable PR slices with measurable acceptance criteria.
3. Keep physics behavior equivalent while changing architecture.
4. Add tests before high-risk refactors where possible.


## 4) Workstream and Milestones

## Milestone M0: Build and project hygiene

Scope:
- Add top-level `CMakeLists.txt` with separate CPU and CUDA targets.
- Add `.gitignore` for generated outputs and binaries.
- Add basic compiler warnings (`-Wall -Wextra`) for CPU target.

Acceptance:
- Fresh clone builds with one command:
  - CPU: `cmake -S . -B build && cmake --build build --target lbm_cpu`
  - GPU (when CUDA available): `cmake --build build --target lbm_gpu`


## Milestone M1: Critical bug fixes and guards

Scope:
- Fix missing math include usage in CPU path.
- Fix GPU destructor memory release (`d_rhoN`).
- Add explicit runtime checks:
  - input file open/parse checks,
  - value constraints (`nx`, `ny`, `a`, `Re`, `Ux0`),
  - CUDA API error handling macro and kernel launch checks.
- Add `max_iterations` safety guard to prevent infinite loops.

Acceptance:
- CPU build succeeds under strict warnings.
- GPU teardown has no invalid free usage.
- Runs terminate safely even if convergence is not reached.


## Milestone M2: Solver architecture cleanup (CPU first)

Scope:
- Introduce `SimulationConfig` and `RunStats` structures.
- Separate concerns:
  - solver core,
  - boundary handling,
  - output writer,
  - convergence controller.
- Replace raw arrays in CPU path with `std::vector<float>` / `std::vector<int>`.
- Consolidate D2Q9 constants and equilibrium computation helpers.

Acceptance:
- CPU output fields remain numerically consistent with pre-refactor baseline
  (within tolerance on representative cases).
- Core classes no longer manually own/delete raw heap arrays.


## Milestone M3: GPU kernel redesign for correctness and clarity

Scope:
- Redesign kernel indexing to avoid redundant thread dimensions for per-node operations.
- Adopt consistent memory layout and access patterns.
- Remove repeated conflicting writes in streaming/collision-related kernels.
- Synchronize and check errors at phase boundaries in debug mode.

Acceptance:
- GPU run completes without illegal memory access.
- CPU vs GPU result difference remains within defined tolerance.
- Kernel structure is documented and reviewable.


## Milestone M4: Verification and automated tests

Scope:
- Add unit tests for `Error_Lp` (L1, L2, Linf equivalent).
- Add small-grid regression test (CPU) with deterministic checks:
  - non-NaN fields,
  - bounded density drift,
  - expected centerline profile shape constraints.
- Optional GPU parity test when CUDA runner is available.

Acceptance:
- `ctest` (or equivalent) passes locally on CPU environment.
- Regression checks prevent accidental physics breakage.


## Milestone M5: UX and documentation improvements

Scope:
- Update README with:
  - problem definition,
  - build/run commands,
  - input parameter meaning,
  - output format and visualization hints.
- Remove platform-specific pause call and improve CLI flow.
- Add configurable print/output interval and concise runtime summary.

Acceptance:
- New user can run CPU path from README only.
- CLI behavior is platform-neutral.


## 5) PR Slicing Strategy

PR-1: Build system and hygiene (M0)
- CMake, gitignore, warning flags.

PR-2: Critical fixes and runtime safety (M1)
- Header fixes, destructor fix, error checks, max iteration.

PR-3: CPU architecture refactor (M2)
- Config structs, modularized CPU solver, RAII containers.

PR-4: GPU kernel correctness refactor (M3)
- Kernel indexing cleanup and launch validation.

PR-5: Tests and CI baseline (M4)
- Unit/regression tests and CPU CI workflow.

PR-6: Docs and usability polish (M5)
- README overhaul and CLI/output improvements.


## 6) Definition of Done

- Build:
  - CPU build succeeds with warnings enabled.
  - GPU build succeeds in CUDA environment.
- Correctness:
  - No invalid frees or illegal access in normal run.
  - Convergence loop has a deterministic stop condition.
- Quality:
  - Unit/regression checks cover critical numerical paths.
  - Core modules are separated and documented.
- Usability:
  - README is sufficient for first run.


## 7) Risk Register and Mitigation

1. Numerical drift after refactor:
   - Mitigation: lock baseline cases and compare per milestone.
2. GPU refactor introduces hidden race conditions:
   - Mitigation: staged kernel rewrites + cuda error checks + small-case parity tests.
3. Scope creep:
   - Mitigation: strict PR slicing and milestone acceptance gates.


## 8) Execution Order

Recommended immediate order:
1. PR-1 (build) -> 2. PR-2 (critical fixes) -> 3. PR-5 (tests baseline) ->
4. PR-3 (CPU refactor) -> 5. PR-4 (GPU refactor) -> 6. PR-6 (docs polish)

Reason:
- Establish build + safety + tests early, then refactor with fast feedback.
