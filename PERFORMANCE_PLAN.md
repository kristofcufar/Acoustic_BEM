# Performance improvement plan — acoustic_BEM

Status as of 2026-11-30. Phase 1 is done and committed (05aa1c7). Phase 2 is done: the building blocks and the DC kernel are committed (c3e33ce), and steps 4–7 (continuous kernel, parallel drivers, integration, tuning) are ready to commit. Phase 3 is planned, only if larger meshes are needed.

## 1. Benchmark setup

- Geometry: unit icosphere (`icosphere(levels)` in `tests/test_sphere_burton_miller.py`), f = 300 Hz, c0 = 343 m/s (ka ≈ 5.5).
- Cases:
  - **DC level 3**: 1280 elements, 3840 DOFs, `DiscontinuousP1Mesh` (default `interior_shifted`, `shift_factor=0.5`).
  - **C level 4**: 5120 elements, 2562 nodes, `ContinuousP1Mesh`.
- Machine: laptop, Intel Core Ultra 7 255H, 16 cores of three kinds (6 P-cores, 8 E-cores, 2 low-power E-cores); Python 3.14, NumPy 2.5 (OpenBLAS), numba 0.68.1 in `.venv` (threading layer `omp`).
- Timings on this laptop vary by about ±15 % between runs (clock and power limits). Compare two versions with an interleaved A/B in one process (`ab7.py` in the refs folder), not with separate runs.
- Timing: all four Burton-Miller operators (`S`, `D`, `Kp`, `NReg`), single process, `verbose=False`.

## 2. Results

All times: 4 BM operators (`S`, `D`, `Kp`, `NReg`) unless noted. Phase 2 column: numba backend (`backend="auto"`, the default when numba is installed), 16 threads.

| Case | Before phase 1 | After phase 1 (NumPy) | After phase 2 (numba) |
|---|---|---|---|
| DC level 3: assembler init (Telles cache) | 10 s | 0 s | 0 s (pack built on first assembly, ≈ 0.3 s) |
| DC level 3: S / D / Kp / NReg | 10.5 / 10.5 / 10.8 / 36 s | fused, all four together | fused, all four together |
| **DC level 3: all 4 operators** | **≈ 77 s** | **≈ 12–14 s** | **≈ 0.45–0.5 s** |
| C level 4: S / D / Kp / NReg | 26 / 22 / 22 / 44 s | fused, all four together | fused, all four together |
| **C level 4: all 4 operators** | **≈ 114 s** | **≈ 11–14 s** | **≈ 0.5 s** |
| BM solve (`np.linalg.solve`) | < 2 s | < 2 s | < 2 s (now the larger cost) |
| Next frequency in a sweep | full rebuild | `set_frequency()` + assemble, ≈ 14 s | `set_frequency()` + assemble, ≈ 0.5 s |
| Progress bar (`verbose=True`) | — | — | no extra cost |

Phase 2, other thread counts (one run, noisy):

| Threads | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| DC level 3 | 4.0 s | 2.0 s | 1.05 s | 0.78 s | 0.69 s | 0.54 s | 0.52 s |
| C level 4 | 4.3 s | 2.1 s | 1.12 s | 0.81 s | 0.68 s | 0.55 s | 0.50 s |

Speed-up over phase 1: ≈ 25×; over the original code: ≈ 150× (DC) and ≈ 230× (C).

Accuracy: phase 1 matrices match the original ones to round-off (max relative difference ≤ 3e-15 for S, D, Kp, N, NReg). Phase 2 matrices match the phase 1 references to ≤ 4.3e-14 (DC lv2, all strategies tested) and ≤ 6.3e-15 (C lv3). The parallel result is bitwise equal to the serial one. The sphere tests pass with both backends.

## 3. Phase 1 — done (pure NumPy)

What was changed:

1. **Vectorized scatter.** The old per-element Python loop that added local rows to the global matrix (≈ 14 M iterations per operator) was the largest single cost: 6.3 s of 7.6 s for the regular part of DC `D`. It is replaced by a direct row write for DC (DOF = 3·element + local node) and by `np.bincount` over the connectivity for continuous elements.
2. **Fused multi-operator assembly.** `assemble_many(ops)` in both assemblers, and `ElementIntegratorCollocation.fused_block(...)`. r, G and dG/dr are evaluated once per row and shared by all operators. `BEMSolver.assemble_matrices` uses it. `assemble(op)` remains as a wrapper.
3. **Batched near and singular rules.** All Telles rules of a row are built in one call (`barycentric_projection_batch`, `telles_rule_batch`, `map_to_physical_batch_rules` in `quadrature.py`). Duffy rules use the three precomputed vertex variants. The per-pair Telles cache is gone: it needed ≈ 1 GB and took 10 s to build. `precompute_telles` is accepted but has no effect.
4. **Maue edge terms (DC, NReg).** For regular elements each unique edge is integrated once, with precomputed `y × t`, using `d·(t × n_x) = t·(n_x × x) − (y × t)·n_x`. Element orientation is applied when the results are scattered (`_build_edge_table`, `_edge_regular_all`). This took NReg from 22 s to 12 s.
5. **Frequency sweeps.** `assembler.set_k(k)` and `assembler.set_frequency(f)` reuse all geometry and quadrature data, and update `integrator.k`, `mesh.k` and `mesh.frequency`.

## 4. Where the time goes

### 4.1 After phase 1 (NumPy, DC level 3, fused, ≈ 13 s)

Approximate split from cProfile:

| Part | Time |
|---|---|
| Maue edges, regular elements (`_edge_regular_all`) | ≈ 3.8 s |
| Kernel evaluation, regular + near blocks (`fused_block`) | ≈ 3.5 s |
| Telles rule construction + near kernels (`_telles_block`) | ≈ 3.2 s (overlaps with the row above) |
| Maue edges, near elements (`maue_edge_terms`, graded rule) | ≈ 2.4 s |
| Own-element polar quadrature (`own_element_ops`) | ≈ 1.1 s |

The cost is now spread across NumPy arithmetic and per-row overhead. More NumPy restructuring will gain little. The next step is compiled, parallel code.

### 4.2 After phase 2 (numba, DC level 3, serial ≈ 4.3 s)

Measured by switching parts off (serial driver, `bench7.py serial` in the refs folder):

| Part | Time (serial) |
|---|---|
| Maue edge terms (regular unique-edge table + graded near edges) | ≈ 1.7 s |
| `S` alone, without edge terms (regular + Telles + polar) | ≈ 1.2 s |
| `D`, `Kp`, `NReg` on top of `S` (same points, shared r and G) | ≈ 1.4 s |

C level 4 serial: ≈ 4.6 s. On 16 threads both cases take ≈ 0.5 s.

The kernels now spend their time on the arithmetic itself: ≈ 80 M kernel evaluations for DC level 3, at ≈ 17 ns of `sin`/`cos`/`sqrt` each, plus the complex arithmetic for the operators. Thread scheduling, output allocation and the progress bar are not significant (step 7). On 16 threads this laptop is limited by power and clock, so a 10 % serial gain no longer shows in the parallel time. Faster assembly needs less work, for example fewer Maue edge points (an accuracy question) or the phase 3 options. More tuning of the kernels will gain little.

## 5. Phase 2 — Numba, multi-core (done)

Goal: DC level 3 from ≈ 14 s down to below 1 s on 16 cores. Reached: ≈ 0.45–0.5 s for DC level 3 and ≈ 0.5 s for C level 4.

Decisions (2026-11-27): numba is an **optional** dependency (extra `acoustic-BEM[fast]`), with automatic fallback to the NumPy path. The NumPy path stays as the reference implementation.

### 5.1 Facts the design is based on

- Regular rule: `quad_order=3` gives Q = 3 points. Telles and Duffy: 10 × 10 = 100 points. Own-element polar rule: 3 × 12 × 12 = 432 points. Maue edges: 6 Gauss points (regular), 4 × 10 points (near, graded).
- Cost estimate for DC level 3, per row: 1280 × 3 (regular) + ≈ 25 × 100 (near) + 1920 × 6 (unique edges) + ≈ 25 × 3 × 40 (near edges) + 432 (own). In total ≈ 80 M kernel evaluations, ≈ 2–3 s serial compiled code. The regular Maue edges are the largest term.
- No TBB is installed, so numba uses the `workqueue` or `omp` threading layer. This is sufficient for one level of `prange`.

### 5.2 Design

1. **Module `acoustic_BEM/numba_backend.py`**: plain `@njit` functions, no classes. It is imported lazily. If numba is missing, the assemblers use the NumPy path.
2. **Packed data, built once per assembler** (`_pack()`, cached on the assembler). All arrays are contiguous float64/int64:
   - geometry: `v0, e1, e2, n_hat, a2, centroids, grad_N (Ne,3,3), conn (Ne,3)`;
   - regular rule: `y_reg (Ne,Q,3), w_reg (Ne,Q), N_reg (Q,3)`;
   - reference rules: GL10 (Telles), Duffy `(3,100,2)` + `(3,100)`, GL12 (polar), GL6/GL10 (edges);
   - collocation: `x (R,3), n_x (R,3), own (R)`; `own = -1` means no own element (DC `vertex`);
   - continuous: `node_in_el` as CSR (`ptr`, `idx`), because numba does not accept a list of arrays;
   - unique-edge table: `eu_y, eu_t, eu_c, eu_wL, eu_s, edge_id, edge_sign, edge_first`.
   - `k` is a kernel argument, so `set_k` / `set_frequency` need no repacking.
3. **Output**: one preallocated `out (n_ops, R, ncols)` complex128 array. `assemble_many` returns `{op: out[i]}` (views). Operator bitmask: S=1, D=2, Kp=4, N=8, NReg=16.
4. **Building blocks** (`@njit`, each a 1:1 port of the NumPy code):
   - `_accum(x, nx, y, w, N, ny, gradN, k, mask, acc)`: same as `fused_block` for one element. G via `cos + 1j*sin`, guard `r == 0 → 1e-16`.
   - `_bary_proj`: clamp and bad-determinant branch of `barycentric_projection_batch`.
   - `_telles_1d(nodes, t0, s0)`: closed-form 3×3 solve, with the fallback to the identity map when any `du <= 0`. This fallback must be reproduced exactly, otherwise single entries differ by ≈ 1e-6.
   - `_telles_rule`, `_duffy_map` (selects one of the three precomputed variants by the local vertex index).
   - `_own_element`: port of `polar_triangle_quad` + `own_element_ops`, including the analytic principal value `-(1/4π) ∫ ê ln R dθ`, and the skip of a sub-triangle when `h < 1e-14 L`.
   - `_maue_edge_near`: breakpoints `{0, s*−δ, s*, s*+δ, 1}` clipped to [0, 1], 10 points per sub-interval.
   - `_edge_regular_row`: unique-edge pass and signed scatter.
5. **DC row kernel** `_assemble_dc(row0, row1, ...)`, `prange` over rows. Per row: one pass over the elements, classified by `|c − x| < thr` (no masks, no `flatnonzero`):
   - own element: polar rule (S, NReg); D and Kp are 0; N uses Telles (as in the NumPy path);
   - near element: Telles rule, plus near Maue edges;
   - regular element: Q-point rule; then the regular edge buffer is computed once and scattered to regular elements only;
   - direct write `out[i, row, 3e + j]`. Rows are independent, so there are no races.
6. **Continuous row kernel** `_assemble_c`: same structure; singular elements from the CSR use the Duffy rule and skip Kp. Scatter `out[i, row, conn[e, j]] += acc[j]` (safe, because each row belongs to one thread).
7. **Progress and threads**: a Python loop over row chunks (≈ R/50 rows) drives `tqdm`; the kernel runs `prange` inside each chunk. Parameter `n_threads` calls `numba.set_num_threads`. The kernel does not call BLAS, so threads do not oversubscribe.
8. **Compilation**: `cache=True`. No `fastmath`, to keep results reproducible against the reference and IEEE-safe near r = 0.
9. **API**: `backend="auto" | "numba" | "numpy"` on both assemblers. `auto` picks numba when it can be imported. All current options must keep working: `maue_edge_terms`, the strategies `interior_shifted` / `centroid` / `vertex`, and any subset of operators.

### 5.2a As built (differences from the design above)

- Building blocks are named `element_ops`, `map_rule`, `bary_proj`, `telles_1d`, `telles_rule`, `own_element`, `maue_edge_near`, `edge_regular_row`, `edge_scatter`. There is no separate Duffy function: `map_rule` maps the precomputed Duffy rule of the local vertex.
- Continuous kernel: no CSR for `node_in_el`. Singular elements are found by checking the 3 node numbers of each element against the row, which is cheap.
- Each kernel is a row body (`_dc_row`, `_c_row`) with a serial driver (`assemble_*_rows`) and a parallel driver (`assemble_*_rows_par`, `prange`, buffers allocated per row). The Python wrappers are `assemble_dc` / `assemble_c` (`parallel=True` by default) and `pack_dc` / `pack_c`.
- The hot building blocks are compiled with `inline="always"`, and the kernels compute `1/r` once per point and multiply by it. Results differ from the NumPy path by round-off only.
- Progress: no row chunks. The drivers are compiled with `nogil=True` and set `done[row] = 1`. With `verbose=True`, `_assemble_numba` (in `matrix_assembly.py`) runs the kernel in a worker thread and polls `done` for tqdm.
- Integration: `backend="auto" | "numba" | "numpy"` and `n_threads=None` on both assemblers; `_resolve_backend` and `_assemble_numba` in `matrix_assembly.py`; the pack is cached on `assembler._pack`. `BEMSolver` needed no change.

### 5.3 Steps

0. Baseline: save reference matrices outside the repo (C lv3, DC lv2 with all 5 operators; also DC lv2 `centroid` and DC lv2 with `maue_edge_terms=False`). Time DC lv3 and C lv4. Smoke-test numba (`prange`, `cache=True`) on Python 3.14 / Windows and record `numba.threading_layer()`.
1. Dependency: numba as an optional extra `[fast]` in `pyproject.toml`; listed in `requirements.dev.txt`. Not in `requirements.txt` (that file is `install_requires`).
2. Building blocks + `tests/test_numba_backend.py`: compare every `@njit` function with its NumPy original on random triangles, including the edge cases (point on an edge, Telles fallback, r → 0). Tolerance 1e-13.
3. DC kernel, serial first (`parallel=False`). Compare full matrices with the references: max relative difference ≤ 1e-12.
4. Continuous kernel, serial. Same comparison.
5. `parallel=True`. Results must be bit-identical to serial. Timing.
6. Integration: `backend` parameter, `_pack`, chunked progress, `n_threads`. Parametrize `tests/test_sphere_burton_miller.py` over both backends.
7. Tuning by timing: `numba.set_parallel_chunksize`, loop order, mask branches hoisted out of the quadrature loop, per-thread edge buffers instead of per-row allocation.
8. Close-out: update the tables in section 2, update notes. Commit in steps (building blocks → DC → continuous → integration). Tables and notes done 2026-11-30; the user commits.

### 5.3a Progress log

- 2026-11-27, step 0 done. numba 0.68.1 works on Python 3.14 / Windows: `prange` + `cache=True` compile in 1.2 s, cached load 0.4 s, threading layer `omp`, 16 threads. Reference matrices are in `C:/Users/kristofc/Doktorat/bem_refs/phase2/` (`ref_C_lv3`, `ref_DC_lv2`, `ref_DC_lv2_centroid`, `ref_DC_lv2_nomaue`, all 5 operators), made by `make_refs.py` in the same folder. Baseline timing on this run (4 BM operators): DC lv3 11.7 s, C lv4 11.2 s. Sphere tests: 13 passed.
- 2026-11-27, step 1 done: optional extra `fast = ["numba>=0.60"]` in `pyproject.toml`, `numba>=0.60` in `requirements.dev.txt`.

- 2026-11-27, step 2 done: `acoustic_BEM/numba_backend.py` with the building blocks `element_ops`, `map_rule`, `bary_proj`, `telles_1d`, `telles_rule`, `own_element`, `maue_edge_near`, `edge_regular_row`, `edge_scatter` (plus `ops_to_mask`, `triangle_area2`). `tests/test_numba_backend.py` (19 tests) compares each block with its NumPy original, tolerance 1e-13 relative. Covered: the Telles fallback branch, clamping in `bary_proj`, a degenerate triangle, r = 0, x on an edge of the own element, operator mask subsets. The largest observed difference is 1.8e-14 (own-element NReg). Note: for x in the element plane, D and Kp are round-off noise (~1e-17), so that test compares on the scale of S.

- 2026-11-27, step 3 done: serial DC row kernel `assemble_dc_rows`, plus `pack_dc` (packed arrays) and the wrapper `assemble_dc(assembler, ops, pack, row0, row1, out)` in `numba_backend.py`. Compared with the reference matrices (script `cmp_dc.py` in the refs folder): max relative difference 4.3e-14 over all 5 operators for `ref_DC_lv2`, `ref_DC_lv2_centroid` and `ref_DC_lv2_nomaue`. Serial DC lv3, 4 BM operators: ≈ 4.6–5.2 s (NumPy: 11.7 s). New tests: kernel vs NumPy assembler on lv1 for `interior_shifted` (with and without edge terms), `centroid`, `vertex`, an operator subset and a partial row range. Findings:
  - `mesh.char_length` is per element, so the near threshold is an array `thr (Ne,)`.
  - numba raises `ZeroDivisionError` on complex division by zero even with `error_model="numpy"`. All functions now use `error_model="numpy"`, and complex values are only multiplied by real reciprocals.
  - `maue_edge_near` needs the `r == 0 → 1e-16` guard of `kernels.r_vec`.
  - `vertex` strategy: on elements that touch x, the graded edge rule produces round-off garbage in both paths (NumPy gives entries of 1e14). The test skips those NReg entries; all other entries match.

- 2026-11-30, step 4 done: serial continuous row kernel `assemble_c_rows`, plus `pack_c` and the wrapper `assemble_c(assembler, ops, pack, row0, row1, out)` in `numba_backend.py`. Singular elements are found directly from `conn` (no CSR needed: the 3-entry check per element is cheap) and use the Duffy rule for the local vertex, with Kp skipped. The scatter `out[s, row, conn[e, j]] += acc` runs in element order, as `np.bincount`. Compared with `ref_C_lv3` (script `cmp_c.py` in the refs folder): max relative difference 4.2e-15 over all 5 operators; subsets `(Kp,)` and `(NReg, S)` also match. Serial C lv4, 4 BM operators: 5.3 s (NumPy: 11.2 s). New tests: kernel vs NumPy assembler on lv2 (all operators), operator subsets including Kp alone, and a partial row range. `tests/test_numba_backend.py`: 26 passed.

- 2026-11-30, step 5 done: each kernel is split into a row body (`_dc_row`, `_c_row`), a buffer helper (`_dc_buffers`, `_c_buffers`) and two drivers: serial `assemble_*_rows` (buffers allocated once) and parallel `assemble_*_rows_par` (`parallel=True`, `prange` over rows, buffers allocated per row). The wrappers `assemble_dc` / `assemble_c` take `parallel=True` (default). Check script `cmp_par.py` in the refs folder: parallel equals serial bitwise for `ref_C_lv3`, `ref_DC_lv2`, `ref_DC_lv2_centroid` and `ref_DC_lv2_nomaue`; difference to the references unchanged (≤ 4.3e-14). Timing (4 BM operators, `omp`, 16 threads): DC lv3 4.59 s serial, **0.47 s parallel**; C lv4 5.33 s serial, **0.50 s parallel** (≈ 10× on 16 threads; goal < 1 s met). New test: parallel vs serial bitwise for DC (with and without edge terms) and C, including a partial row range. `test_numba_backend.py` + `test_sphere_burton_miller.py`: 42 passed.

- 2026-11-30, step 6 done: both assemblers take `backend="auto" | "numba" | "numpy"` (default `"auto"`) and `n_threads=None`. `_resolve_backend` (in `matrix_assembly.py`) picks numba when `acoustic_BEM.numba_backend` imports, else NumPy; `backend="numba"` without numba raises `ImportError` with the install hint. `assemble_many` dispatches to `_assemble_numba`, which builds the pack once (`assembler._pack`, reused after `set_k` / `set_frequency`), sets the thread count for the call only, and with `verbose=True` runs row chunks of `max(ceil(R/50), 4·threads)` rows for tqdm. Results are views into one `(n_ops, R, ncols)` array. `BEMSolver` needs no change. Tests: kernel tests pin their reference assemblers to `backend="numpy"`; new tests for backend resolution and for `assemble_many` with `backend="numba"` (verbose and not, `n_threads=2`, pack reuse after `set_frequency`); the sphere fixtures are parametrized over `numpy` and `numba` (numba skipped if not installed). 59 passed. Fallback checked with numba blocked: `auto` → `numpy`. End-to-end through `BEMSolver.assemble_matrices`, 4 BM operators, 16 threads: DC lv3 0.77 s first call (incl. pack + compile cache load), 0.50 s for the next frequency; C lv4 0.53 s. With `n_threads=4`: C lv4 1.10 s. With `verbose=True` (chunked): C lv4 0.74 s, so the chunking costs ≈ 0.2 s; candidate for step 7 (fewer chunks or dynamic scheduling).

- 2026-11-30, step 7 done. The machine is a hybrid CPU (Intel Core Ultra 7 255H: 6 P-cores, 8 E-cores, 2 LP E-cores), and laptop timings vary by ±15 % between runs, so changes were compared with an interleaved A/B in one process (`ab7.py` in the refs folder, old module vs new; `bench7.py` for the other measurements). Findings and changes:
  - **Scheduling is not the bottleneck.** `numba.set_parallel_chunksize` (1–32) changes nothing beyond noise. Scaling vs 1 thread: 5.2× at 6 threads, 8× at 16 threads, as expected for the slower E-cores and the all-core clock drop. No change made.
  - **Output allocation** (page faults on the ≈ 1 GB `out` array): ≤ 0.05 s. No change made.
  - **Hot building blocks inlined** (`inline="always"` on `_green`, `element_ops`, `map_rule`, `bary_proj`, `telles_1d`, `telles_rule`, `edge_scatter`) and **one division per point** (`inv_r = 1/r`, multiplied everywhere instead of `/ r`). Serial A/B: DC lv3 −6 %, C lv4 −14 %. Parallel: no difference beyond noise, because the all-core run is limited by power/clock, not by instruction count. Kept, because it does not hurt and helps with fewer threads. Matrices change by round-off only: vs references C lv3 6.3e-15, DC lv2 ≤ 4.3e-14; parallel is still bitwise equal to serial.
  - **Progress bar without chunks.** Chunking for tqdm cost ≈ 4 ms per chunk (a thread barrier, waiting for the slowest core): +0.06 s for 10 chunks, +0.2 s for 50. Now the drivers are compiled with `nogil=True` and set `done[row] = 1` per finished row. With `verbose=True`, `_assemble_numba` runs the kernel over all rows in a worker thread (with the thread count set there too, because `numba.set_num_threads` is thread-local) and polls `done` every 0.1 s for tqdm. Exceptions in the worker are re-raised. Verbose now costs nothing: DC lv3 0.45 s verbose vs 0.48 s quiet, C lv4 0.53 s vs 0.53 s, results bitwise identical.
  - Not done, because the measurements show no gain is available in the parallel run: per-thread buffers instead of per-row allocation (≈ 60 kB per row, negligible against ≈ 2 ms of work per row), and hoisting the mask branches out of the quadrature loop.
  - Final timing (4 BM operators, 16 threads, `assemble_many`): DC lv3 ≈ 0.45–0.5 s, C lv4 ≈ 0.5 s, with or without progress bar. The remaining serial cost is the work itself: ≈ 17 ns of trig + sqrt per kernel evaluation and ≈ 80 M evaluations for DC lv3. Further gains need less work (for example fewer Maue edge points or an H-matrix, phase 3), not more tuning. Tests: 59 passed.

### 5.4 Risks

- Missing the Telles fallback branch. Covered by the step-2 unit tests.
- Different summation order gives ≈ 1e-14 differences. Acceptable.
- Python 3.14 + numba 0.68 on Windows. Checked in step 0, before any porting.
- JIT compile time of several seconds on the first run after a source change. `cache=True` covers later runs.
- Behaviour change: with numba installed, existing code uses the numba backend by default (`backend="auto"`). Results differ from the NumPy path by round-off only. Pass `backend="numpy"` to get the reference path.

### 5.5 Out of scope for phase 2

- The Telles singular-point correction (`u* = ξ* + η*`, `v* = η*/(ξ* + η*)`, see section 8). It changes the matrices deliberately, so it gets its own commit and accuracy check after phase 2.
- `evaluate_field` with numba.

## 6. Phase 3 — only if larger meshes are needed (memory)

Dense complex128 matrices grow as O(N²): DC level 3 = 236 MB per matrix; DC level 4 (15 360 DOFs) = 3.8 GB per matrix, so the 4 BM matrices need ≈ 15 GB.

Options, in increasing effort:

1. Assemble the two combined BM matrices directly, `A = (D − C) + α NReg` and `B = S + α (C_h + K')`. This halves memory and avoids temporaries. It needs α and the free terms known at assembly time.
2. complex64 storage (check the accuracy impact first).
3. Iterative solver (GMRES) with a preconditioner, so the matrix is not factorized.
4. H-matrix / ACA compression, or a fast multipole method (FMM), to bring memory from O(N²) to roughly O(N log N). This is a much larger project.

## 7. Verification procedure (use for every change)

1. **Before** changing the assembly code, save reference matrices with the current code. Use C level 3 and DC level 2, all operators `("S", "D", "Kp", "N", "NReg")`:

   ```python
   import sys, numpy as np
   sys.path.insert(0, "tests")
   from test_sphere_burton_miller import icosphere
   from acoustic_BEM import (Body, Field, Mesh, ElementIntegratorCollocation,
                             ContinuousP1Mesh, DiscontinuousP1Mesh, BEMSolver)
   from acoustic_BEM.matrix_assembly import ContinuousAssembler, DiscontinuousAssembler

   OPS = ("S", "D", "Kp", "N", "NReg")
   def build(kind, lv):
       V, F = icosphere(lv)
       m = Mesh(Body(V, F, np.ones(len(V), complex), None, frequency=300.0), None, Field())
       integ = ElementIntegratorCollocation(m.k)
       if kind == "C":
           return ContinuousAssembler(ContinuousP1Mesh(m), integ,
                                      backend="numpy")
       return DiscontinuousAssembler(DiscontinuousP1Mesh(m), integ,
                                     backend="numpy")

   for kind, lv in (("C", 3), ("DC", 2)):
       M = BEMSolver(build(kind, lv)).assemble_matrices(OPS, verbose=False)
       np.savez(f"ref_{kind}.npz", **M)   # later: compare with np.load
   ```

   Keep the `.npz` files outside the repository. Use `backend="numpy"` for references: the default `"auto"` picks numba when it is installed. The phase 2 references and comparison scripts are in `C:/Users/kristofc/Doktorat/bem_refs/phase2/` (`make_refs.py`, `cmp_dc.py`, `cmp_c.py`, `cmp_par.py`; timing: `bench7.py`, `ab7.py`).
2. **After** the change: the max relative difference `|A_new − A_ref|_max / |A_ref|_max` must be ≤ ~1e-12 for every operator. Exception: a change that deliberately alters the quadrature, which then needs its own accuracy check.
3. Run `python -m pytest tests/test_sphere_burton_miller.py tests/test_numba_backend.py -q`. The sphere tests check the exact monopole and dipole sphere solutions for direct and Burton-Miller, continuous and DC, with both backends. The numba tests compare every building block and both kernels with the NumPy path. A change to the NumPy path must also be made in `numba_backend.py`, and the other way round.
4. Time DC level 3 and C level 4 with `assemble_many(("S", "D", "Kp", "NReg"))` and update the table in section 2.

## 8. Related open items (not performance)

- The DC `vertex` collocation strategy is unusable: BM error is ≈ 100%, because there is no own-element treatment.
- The DC `centroid` strategy works (least squares) but is less accurate: 1–17% on a level-2 sphere.
- `telles_rule` receives the barycentric projection (ξ*, η*) as the singular point of the collapsed (u, v) square. The consistent point would be u* = ξ* + η*, v* = η*/(ξ* + η*). Accuracy is currently acceptable. Phase 2 is done, so this is the next candidate. It changes the matrices slightly, so it needs new reference matrices and an accuracy check, and it must be changed in both `quadrature.py` (`telles_rule_batch`) and `numba_backend.py` (`telles_rule`).
- Continuous P1 Burton-Miller is limited to ≈ 2–9% error, because the HBIE is not valid at C0 vertices. Use DC elements for BM.
- `tests/test_basic.py` is the template file and imports a module `source` that does not exist.
- `acoustic_BEM` imports `tqdm.notebook`, which ties progress bars to Jupyter. This applies to the numba progress bar too; in a terminal it prints a text fallback.
- DC `vertex` strategy: on elements that touch x, the graded Maue edge rule gives round-off garbage in NReg (entries up to 1e14) in both backends.
