# Performance improvement plan — acoustic_BEM

Status as of 2026-11-27. Phase 1 is done and committed (05aa1c7). Phase 2 is in progress. Phase 3 is planned.

## 1. Benchmark setup

- Geometry: unit icosphere (`icosphere(levels)` in `tests/test_sphere_burton_miller.py`), f = 300 Hz, c0 = 343 m/s (ka ≈ 5.5).
- Cases:
  - **DC level 3**: 1280 elements, 3840 DOFs, `DiscontinuousP1Mesh` (default `interior_shifted`, `shift_factor=0.5`).
  - **C level 4**: 5120 elements, 2562 nodes, `ContinuousP1Mesh`.
- Machine: 16 cores, Python 3.14, NumPy 2.5 (OpenBLAS), numba 0.68.1 available in `.venv`.
- Timing: all four Burton-Miller operators (`S`, `D`, `Kp`, `NReg`), single process, `verbose=False`.

## 2. Results so far

| Case | Before phase 1 | After phase 1 |
|---|---|---|
| DC level 3: assembler init (Telles cache) | 10 s | 0 s |
| DC level 3: S / D / Kp / NReg | 10.5 / 10.5 / 10.8 / 36 s | fused, all four together |
| **DC level 3: all 4 operators** | **≈ 77 s** | **≈ 14 s** |
| C level 4: S / D / Kp / NReg | 26 / 22 / 22 / 44 s | fused, all four together |
| **C level 4: all 4 operators** | **≈ 114 s** | **≈ 14 s** |
| BM solve (`np.linalg.solve`) | < 2 s | < 2 s |
| Next frequency in a sweep | full rebuild | `set_frequency()` + assemble, ≈ 14 s |

The new matrices match the old ones to round-off (max relative difference ≤ 3e-15 for S, D, Kp, N, NReg).

## 3. Phase 1 — done (pure NumPy)

What was changed:

1. **Vectorized scatter.** The old per-element Python loop that added local rows to the global matrix (≈ 14 M iterations per operator) was the largest single cost: 6.3 s of 7.6 s for the regular part of DC `D`. It is replaced by a direct row write for DC (DOF = 3·element + local node) and by `np.bincount` over the connectivity for continuous elements.
2. **Fused multi-operator assembly.** `assemble_many(ops)` in both assemblers, and `ElementIntegratorCollocation.fused_block(...)`. r, G and dG/dr are evaluated once per row and shared by all operators. `BEMSolver.assemble_matrices` uses it. `assemble(op)` remains as a wrapper.
3. **Batched near and singular rules.** All Telles rules of a row are built in one call (`barycentric_projection_batch`, `telles_rule_batch`, `map_to_physical_batch_rules` in `quadrature.py`). Duffy rules use the three precomputed vertex variants. The per-pair Telles cache is gone: it needed ≈ 1 GB and took 10 s to build. `precompute_telles` is accepted but has no effect.
4. **Maue edge terms (DC, NReg).** For regular elements each unique edge is integrated once, with precomputed `y × t`, using `d·(t × n_x) = t·(n_x × x) − (y × t)·n_x`. Element orientation is applied when the results are scattered (`_build_edge_table`, `_edge_regular_all`). This took NReg from 22 s to 12 s.
5. **Frequency sweeps.** `assembler.set_k(k)` and `assembler.set_frequency(f)` reuse all geometry and quadrature data, and update `integrator.k`, `mesh.k` and `mesh.frequency`.

## 4. Where the time goes now (DC level 3, fused, ≈ 13 s)

Approximate split from cProfile:

| Part | Time |
|---|---|
| Maue edges, regular elements (`_edge_regular_all`) | ≈ 3.8 s |
| Kernel evaluation, regular + near blocks (`fused_block`) | ≈ 3.5 s |
| Telles rule construction + near kernels (`_telles_block`) | ≈ 3.2 s (overlaps with the row above) |
| Maue edges, near elements (`maue_edge_terms`, graded rule) | ≈ 2.4 s |
| Own-element polar quadrature (`own_element_ops`) | ≈ 1.1 s |

The cost is now spread across NumPy arithmetic and per-row overhead. More NumPy restructuring will gain little. The next step is compiled, parallel code.

## 5. Phase 2 — Numba, multi-core (in progress)

Goal: DC level 3 from ≈ 14 s down to below 1 s on 16 cores.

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

### 5.3 Steps

0. Baseline: save reference matrices outside the repo (C lv3, DC lv2 with all 5 operators; also DC lv2 `centroid` and DC lv2 with `maue_edge_terms=False`). Time DC lv3 and C lv4. Smoke-test numba (`prange`, `cache=True`) on Python 3.14 / Windows and record `numba.threading_layer()`.
1. Dependency: numba as an optional extra `[fast]` in `pyproject.toml`; listed in `requirements.dev.txt`. Not in `requirements.txt` (that file is `install_requires`).
2. Building blocks + `tests/test_numba_backend.py`: compare every `@njit` function with its NumPy original on random triangles, including the edge cases (point on an edge, Telles fallback, r → 0). Tolerance 1e-13.
3. DC kernel, serial first (`parallel=False`). Compare full matrices with the references: max relative difference ≤ 1e-12.
4. Continuous kernel, serial. Same comparison.
5. `parallel=True`. Results must be bit-identical to serial. Timing.
6. Integration: `backend` parameter, `_pack`, chunked progress, `n_threads`. Parametrize `tests/test_sphere_burton_miller.py` over both backends.
7. Tuning by timing: `numba.set_parallel_chunksize`, loop order, mask branches hoisted out of the quadrature loop, per-thread edge buffers instead of per-row allocation.
8. Close-out: update the tables in section 2, update notes. Commit in steps (building blocks → DC → continuous → integration).

### 5.3a Progress log

- 2026-11-27, step 0 done. numba 0.68.1 works on Python 3.14 / Windows: `prange` + `cache=True` compile in 1.2 s, cached load 0.4 s, threading layer `omp`, 16 threads. Reference matrices are in `C:/Users/kristofc/Doktorat/bem_refs/phase2/` (`ref_C_lv3`, `ref_DC_lv2`, `ref_DC_lv2_centroid`, `ref_DC_lv2_nomaue`, all 5 operators), made by `make_refs.py` in the same folder. Baseline timing on this run (4 BM operators): DC lv3 11.7 s, C lv4 11.2 s. Sphere tests: 13 passed.
- 2026-11-27, step 1 done: optional extra `fast = ["numba>=0.60"]` in `pyproject.toml`, `numba>=0.60` in `requirements.dev.txt`.

- 2026-11-27, step 2 done: `acoustic_BEM/numba_backend.py` with the building blocks `element_ops`, `map_rule`, `bary_proj`, `telles_1d`, `telles_rule`, `own_element`, `maue_edge_near`, `edge_regular_row`, `edge_scatter` (plus `ops_to_mask`, `triangle_area2`). `tests/test_numba_backend.py` (19 tests) compares each block with its NumPy original, tolerance 1e-13 relative. Covered: the Telles fallback branch, clamping in `bary_proj`, a degenerate triangle, r = 0, x on an edge of the own element, operator mask subsets. The largest observed difference is 1.8e-14 (own-element NReg). Note: for x in the element plane, D and Kp are round-off noise (~1e-17), so that test compares on the scale of S.

- 2026-11-27, step 3 done: serial DC row kernel `assemble_dc_rows`, plus `pack_dc` (packed arrays) and the wrapper `assemble_dc(assembler, ops, pack, row0, row1, out)` in `numba_backend.py`. Compared with the reference matrices (script `cmp_dc.py` in the refs folder): max relative difference 4.3e-14 over all 5 operators for `ref_DC_lv2`, `ref_DC_lv2_centroid` and `ref_DC_lv2_nomaue`. Serial DC lv3, 4 BM operators: ≈ 4.6–5.2 s (NumPy: 11.7 s). New tests: kernel vs NumPy assembler on lv1 for `interior_shifted` (with and without edge terms), `centroid`, `vertex`, an operator subset and a partial row range. Findings:
  - `mesh.char_length` is per element, so the near threshold is an array `thr (Ne,)`.
  - numba raises `ZeroDivisionError` on complex division by zero even with `error_model="numpy"`. All functions now use `error_model="numpy"`, and complex values are only multiplied by real reciprocals.
  - `maue_edge_near` needs the `r == 0 → 1e-16` guard of `kernels.r_vec`.
  - `vertex` strategy: on elements that touch x, the graded edge rule produces round-off garbage in both paths (NumPy gives entries of 1e14). The test skips those NReg entries; all other entries match.

### 5.4 Risks

- Missing the Telles fallback branch. Covered by the step-2 unit tests.
- Different summation order gives ≈ 1e-14 differences. Acceptable.
- Python 3.14 + numba 0.68 on Windows. Checked in step 0, before any porting.
- JIT compile time of several seconds on the first run after a source change. `cache=True` covers later runs.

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
           return ContinuousAssembler(ContinuousP1Mesh(m), integ)
       return DiscontinuousAssembler(DiscontinuousP1Mesh(m), integ)

   for kind, lv in (("C", 3), ("DC", 2)):
       M = BEMSolver(build(kind, lv)).assemble_matrices(OPS, verbose=False)
       np.savez(f"ref_{kind}.npz", **M)   # later: compare with np.load
   ```

   Keep the `.npz` files outside the repository.
2. **After** the change: the max relative difference `|A_new − A_ref|_max / |A_ref|_max` must be ≤ ~1e-12 for every operator. Exception: a change that deliberately alters the quadrature, which then needs its own accuracy check.
3. Run `python -m pytest tests/test_sphere_burton_miller.py -q`. It checks the exact monopole and dipole sphere solutions for direct and Burton-Miller, continuous and DC.
4. Time DC level 3 and C level 4 with `assemble_many(("S", "D", "Kp", "NReg"))` and update the table in section 2.

## 8. Related open items (not performance)

- The DC `vertex` collocation strategy is unusable: BM error is ≈ 100%, because there is no own-element treatment.
- The DC `centroid` strategy works (least squares) but is less accurate: 1–17% on a level-2 sphere.
- `telles_rule` receives the barycentric projection (ξ*, η*) as the singular point of the collapsed (u, v) square. The consistent point would be u* = ξ* + η*, v* = η*/(ξ* + η*). Accuracy is currently acceptable, but this would be worth correcting together with phase 2. It changes the matrices slightly, so re-run the accuracy tests.
- Continuous P1 Burton-Miller is limited to ≈ 2–9% error, because the HBIE is not valid at C0 vertices. Use DC elements for BM.
- `tests/test_basic.py` is the template file and imports a module `source` that does not exist.
- `acoustic_BEM` imports `tqdm.notebook`, which ties progress bars to Jupyter.
