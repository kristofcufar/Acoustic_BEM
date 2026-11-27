# Performance improvement plan — acoustic_BEM

Status as of 2026-11-27. Phase 1 is done (not yet committed at the time of writing). Phases 2 and 3 are planned.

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

## 5. Phase 2 — next: Numba, multi-core (expected ≥ 10×)

Goal: DC level 3 from ≈ 14 s down to roughly 1–2 s on 16 cores.

Design:

1. **Precompute k-independent tables once per mesh** (they can be stored on the assembler and reused by `set_k`):
   - regular rule: `y_reg (Ne, Q, 3)`, `w_reg (Ne, Q)`, `N_reg (Q, 3)`;
   - element data: `n_hat (Ne, 3)`, `grad_N (Ne, 3, 3)`, `v0/e1/e2`, `char_length`, `centroids`;
   - unique-edge table: `_eu_y`, `_eu_t`, `_eu_c`, `_eu_wL`, `_eu_s`, `_edge_id`, `_edge_sign`, `_edge_first`;
   - Duffy reference rules (3 variants) and Gauss–Legendre nodes for Telles.
2. **One `@njit(parallel=True)` row kernel** with `prange` over collocation rows. Per row:
   - classify elements by distance (own / near / regular, plus singular for continuous);
   - regular elements: loop over quadrature points and accumulate all requested operators at once (`S`, `D`, `Kp`, `N`, `NReg`) into the output rows;
   - near elements: build the Telles rule inline (the cubic coefficients are a 3×3 solve per direction; write it out explicitly), then the same accumulation;
   - continuous singular elements: Duffy rule, skipping `Kp`;
   - DC own element: polar rule with the analytic principal value (port `polar_triangle_quad` + `own_element_ops`);
   - Maue edge terms: unique-edge loop for regular elements, graded rule for near elements;
   - scatter: DC writes rows directly; continuous accumulates into the row with the connectivity (no race, because each row belongs to one thread).
3. **Operator selection**: pass a small integer mask (S=1, D=2, Kp=4, N=8, NReg=16) to the kernel. This avoids Python-level dispatch.
4. **Keep the NumPy path** as the reference implementation, for example `backend="numpy" | "numba"` on the assembler, with numba as the default once it is validated.
5. Optional: `evaluate_field` with the same approach (prange over field points). Lower priority, because it is already vectorized.

Notes:
- First-call JIT compile time (seconds). Use `cache=True`.
- Complex arithmetic in numba is fine. Write `exp(1j*k*r)` as `cos + 1j*sin` only if profiling shows a benefit.
- Control the thread count with `numba.set_num_threads`. Make sure OpenBLAS threads do not oversubscribe during assembly.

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
