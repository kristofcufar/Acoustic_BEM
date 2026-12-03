# Accuracy plan

Goal: every supported BEM path reaches the accuracy and convergence rate that the
literature reports for its element type and formulation, verified on the exact
sphere. Written 2026-11-30, after a literature study (section 2) and diagnostic
runs (section 3).

Supported paths (after the removal of the DC `vertex` / `centroid` strategies):

| Element | Collocation | Formulations | BC |
|---|---|---|---|
| C P1 | mesh vertices, solid-angle free term | direct CBIE, Burton-Miller (BM) | Neumann, Dirichlet |
| DC P1 | 3 interior points per element, `shift_factor` (default 0.5) | direct CBIE, BM | Neumann, Dirichlet |

Benchmark scripts (outside the repo): `C:/Users/kristofc/Doktorat/bem_refs/sphere_study/`
(`sphere_study.py`, `followup.py`, `residuals.py`, `shift_scan.py`, `shift_ka.py`).
Run them from the repository root. Literature PDFs are in `literature/` (gitignored).

## 1. Current state (exact sphere, a = 1, ka = 2.748, relative L2 error at the DOFs)

Mesh levels: lv1/2/3/4 = 3.9 / 7.6 / 15.2 / 30.3 elements per wavelength (EPW).

| Path | lv2 (n = 0/1/2) | finest (n = 0/1/2) | observed rate |
|---|---|---|---|
| DC Neumann direct | 0.52 / 1.1 / 2.6 % | lv3: 0.14 / 0.28 / 0.64 % | O(h²) |
| DC Neumann BM α=i/k | 1.6 / 1.7 / 2.8 % | lv3: 0.74 / 0.79 / 1.4 % | **O(h)** |
| C Neumann direct | 5.0 / 1.3 / 3.7 % | lv4: 0.37 / 0.10 / 0.23 % | O(h²) |
| C Neumann BM α=i/k | 5.6 / 8.0 / 30 % | lv4: 1.1 / 2.1 / 8.8 % | **O(h)** |
| DC Dirichlet direct (q) | 1.8 / 7.0 / 22 % | lv3: 0.99 / 3.5 / 11 % | **O(h)** for n ≥ 1 |
| C Dirichlet direct (q) | 4.9 / 1.6 / 4.1 % | lv4: 0.93 / 0.86 / 0.90 % | **stalls** at ~0.9 % |
| Field r = 2a (all paths) | | 0.06 – 2 % | |
| Resonance ka ≈ π, BM | DC lv2 1.8 %, C lv3 2.7 % (flat over sweep) | | direct fails (362 % C, 13 % DC) |

## 2. Literature: what accuracy to expect

### 2.1 Convergence rates

- **Atkinson (1997), §5.4 and §9.2** (`literature/The numerical solution ... Atkinson.pdf`):
  collocation with piecewise polynomials of degree r on a surface approximated by
  interpolation of degree r converges O(h^(r+1)); superconvergence O(h^(r+2)) at the
  nodes only for even r on symmetric triangulations. For P1 on flat triangles the
  target is **O(h²)**, for both the unknown and the geometry error. No gain from
  superconvergence is expected for r = 1 on the faceted sphere.
- Atkinson Table 9.7: first-kind (single-layer) collocation with constant elements at
  centroids converged only **O(h)**. First-kind equations are less forgiving than
  second-kind ones (relevant for the Dirichlet path, which solves S q = (D − C) φ).
- **Marburg (2002)**, eq. 3.10 (`2002_Marburg_JCA.pdf`): duct example, e ∝ k²h² for
  linear elements. Six linear (or constant) elements per wavelength give **10–15 %**
  error in magnitude; six constant elements give about 10 %.
- **Treeby & Pan (2009)** (`1-s2.0-S0955799709001283-main.pdf`): with linear geometry
  the geometric discretisation becomes the limiting factor; higher-order field
  interpolation then gives no gain. Quadrature errors are negligible next to
  discretisation errors at engineering accuracy.

### 2.2 Element type and collocation point position

- **Marburg & Schneider (2003)** (`2003_Marburg_Schneider_JCA.pdf`): discontinuous
  elements with nodes at the zeros of orthogonal polynomials (P1L) are much more
  accurate than P1c or equidistant P1e (one to two orders of magnitude in their duct
  tables). For triangles the optimum is b = a/2 ≈ 0.167, i.e. barycentric
  (2/3, 1/6, 1/6) — exactly our `shift_factor = 0.5`. The optimum moves with
  frequency. Linear continuous elements are "the most unreliable and inefficient".
- **Marburg (2008), Discretization requirements, §11.6** (`Discretization_Requirements...pdf`):
  the Legendre-zero recommendation holds for problems "essentially related to the
  inversion of the double layer potential operator. In case of mixed problems and
  when using the hypersingular operator, it is likely that other optimal locations of
  nodes will be found." This matches our BM finding in section 3.2.
- **Preuss et al. (2022) review, §2.6** (`2022_Preuss_...pdf`): avoid P1c and P0;
  P1 discontinuous is acceptable with collocation at the zeros of orthogonal
  polynomials, but the right choice "depends on the integral operator and on the
  boundary conditions". Linear geometry is enough in practice; curved geometry matters
  only for analytic validation on curved bodies such as the sphere.

### 2.3 Burton-Miller

- **Wu, Ye & Jiang (2018)** (`1-s2.0-S0045782517307703-main.pdf`): continuous P1 BM on
  flat triangles needs C^(1,α) at the collocation point. They move each collocation
  point off its node into one adjacent element (non-singular BM, analytic line
  integrals). Pulsating sphere: BM error **1.00 % / 1.23 % / 1.52 %** with
  2402 / 4058 / 5402 nodes near the fictitious frequencies; CBIE 22–28 % there.
  Away from them BM is "a little bit worse than the CBIE".
- **Langrenne, Garcia & Bonnet (2015)** (`burton_cl_v6.pdf`): keeps nodal collocation
  with C0 elements and evaluates the hypersingular operator indirectly through
  discretised Calderón identities (only weakly singular integrals). Linear T3 is
  clearly worse than T6 at the same node count. They propose α = ik/(k² + μ) to fix
  conditioning at low k without loss of accuracy.
- **Sladek & Sladek (1996)** (`1-s2.0-0955799795000801-main.pdf`): regularising the
  derivative BIE at element junctions requires continuous potential gradients there;
  C0 results that look acceptable are not reliable.
- **Liu & Rizzo (1992)** (`awcfjnl_1992.pdf`): weakly singular form of the HBIE; best
  coupling found near β = i/k.
- **Marburg (2016)** (`document.pdf`): the sign of α must match the time convention;
  the wrong sign can give completely wrong results (more than 25 % at high ka on a
  sphere, negative radiated power on resonators). Kress and Amini (e^(−iωt)) found i/k
  close to optimal. Our run: +i/k is better or equal on the sphere (C lv3 n=1 ka=8:
  3.6 % vs 5.8 % for −i/k), so our sign is consistent.
- **Kreuzer (2024)**, arXiv 2405.10722 (read online): at low ka the BM error with
  α = i/k is higher than the CBIE error; the Duhamel factor i|k|/max(|k|², 50) is
  "almost optimal" for the unit sphere.

### 2.4 Reference implementations

- **NumCalc, Kreuzer et al. (2024)** (`1-s2.0-S0955799724000171-main.pdf`): constant
  elements + BM converge O(h) (error ∝ 1/√N). At fine meshes the error rose with N
  because of the quasi-singular quadrature (Gauss order capped at 6) until the
  quadrature was refined. Irregular (cube-projected) sphere meshes gave larger errors
  than icosahedral ones.
- arXiv 2611.12742 (read online): constant elements, BM, rigid sphere at 6 EPW
  ≈ 2 % complex error; at ka = π CBIE 14.4 dB rms vs BM 0.03 dB.

Not read in detail: Golberg (ed., 1990), `8.Numerical Solution of Integral
Equations.pdf` (scanned; its theory chapters are covered by Atkinson).

### 2.5 Targets derived from the literature

| Path | Target rate | Target level | Status |
|---|---|---|---|
| DC Neumann direct | O(h²) | ≤ ~1 % at 8 EPW for n ≤ 1 | met |
| DC Neumann BM | O(h²), same as CBIE | ≤ 1.5 × direct | **not met** (O(h)) |
| C Neumann direct | O(h²) | — | met |
| C Neumann BM | O(h²) (Wu 2018) | ~1 % at ~2400 nodes (Wu: n = 0) | n = 0 met, n ≥ 1 **not met** |
| Dirichlet q (C, DC) | O(h²) at collocation points | field ≤ Neumann field error | **not met** |
| Resonances | BM error flat across interior eigenfrequencies | | met |
| Quadrature | not limiting | matrix error ≤ 1e-5 vs a converged reference | DC D ~3e-3 (hidden today) |

## 3. Diagnostics run for this plan

### 3.1 Residual test (`residuals.py`)

Exact sphere solution inserted into the discrete equations, no solve. CBIE residual
falls ×3.7–4 per level (O(h²)) for both C and DC. HBIE residual falls only ×2 (O(h))
for both, and grows strongly with mode n. The pointwise residual of an order-1
operator is not a clean error measure, so this localises the problem to the HBIE rows
but does not prove a bug by itself.

### 3.2 DC shift scan (`shift_scan.py`, `shift_ka.py`)

BM α = i/k, Neumann, lv2 → lv3, n = 0/1/2:

| shift | BM rate (×/level) | BM lv3 error, ka = 2.748 | direct lv3 |
|---|---|---|---|
| 0.35 | ×1.7–2.5 | 0.36 / 0.55 / 1.30 % | 0.28 / 0.20 / 0.57 % |
| **0.40** | **×3.7–3.9** | **0.13 / 0.27 / 0.53 %** | 0.22 / 0.23 / 0.58 % |
| 0.45 | ×2.4–2.7 | 0.44 / 0.48 / 0.76 % | 0.16 / 0.25 / 0.61 % |
| 0.50 (default) | ×2.0–2.2 | 0.74 / 0.79 / 1.37 % | 0.14 / 0.28 / 0.64 % |

The 0.40 result holds at ka = 1, 2.748, 5 and 7 (rate ×3.7–4.0 every time; BM within
about 1.3 × direct). The optimum is sharp: 0.35 and 0.45 are back to O(h). This
points to an O(h) error term in the HBIE rows whose coefficient changes sign near
shift ≈ 0.4. Direct CBIE is O(h²) for every shift; its error changes only slightly.

### 3.3 Other checks

- Near-element quadrature: replacing the 10-point Telles rule by a 40-point rule
  changes no sphere error beyond the third digit, so quadrature does not cause the
  BM O(h).
- Dirichlet q (DC) does not depend on the shift (0.4 and 0.5 give the same errors).
  Measured at the collocation points against ∇φ·n_facet, n = 1 converges ×3.3 and
  n = 2 ×2.2 per level. The vertex DOF values add extrapolation error on top.
- The DC direct resonance moves from ka = π to about 3.18 on the lv2 facets and is
  narrow; it is real but easy to miss with a coarse sweep.

## 4. Work packages

Priority order. Each package needs the sphere tests and the numba/NumPy equivalence
tests to stay green (`python -m pytest tests -q`). Any change to an operator must be
made in both `matrix_assembly.py`/`integrators.py` and `numba_backend.py`.

### WP1 — DC Burton-Miller to O(h²) (high) — DONE 2026-11-30

Result: default `shift_factor` changed 0.5 → 0.4 (`acoustic_BEM/elements/DC_p1.py`),
new test `test_discontinuous_bm_convergence_rate`, DC tolerances tightened
(direct 1.5 %, BM 1.5–2 % at lv2). Scripts: `bem_refs/wp1/` (`h2_normal.py`,
`robust.py`).

- H2 (normal mismatch) rejected: facet-normal Neumann data at shift 0.5 do not
  restore O(h²) (n = 0 BM ratio ×1.0, n = 1 ×2.5) and make the direct solve worse.
- H1 (operator-dependent collocation optimum) accepted. Shift 0.40 is the best or
  near-best on regular icosphere, jittered icosphere (0.25 h vertex noise) and
  cube-projected sphere, at ka = 0.5, 2.748 and 6. BM rate lv2 → lv3: ×3.2–4.4
  (×1.8–3.2 at 0.5). At ka = 6 the optimum drifts to ~0.38, with errors close to 0.40.
- Sphere ka = 2.748, lv3, n = 0/1/2: BM α=i/k 0.74/0.79/1.37 % → 0.13/0.27/0.53 %;
  BM α=1j 0.76/1.50/3.40 % → 0.15/0.30/0.56 %; direct 0.14/0.28/0.64 % →
  0.22/0.23/0.58 % (still O(h²)).
- Side effects: the DC direct resonance on the lv2 facets moves closer to ka = π
  (9.4 % at exactly π); BM is unaffected. `maue_edge_terms=False` stays broken.
- Root cause of the O(h) HBIE term at other shifts is not derived analytically.
  The optimum is a cancellation point, so on very distorted meshes BM may fall back
  towards O(h); the jittered and cube-sphere checks show it holds on moderately
  irregular meshes.

Original plan:


1. Root cause of the O(h) HBIE term. Test these hypotheses in order:
   - H1, collocation position: the superconvergent point of the hypersingular
     operator differs from that of the double layer (Marburg 2008, §11.6). Shift scan
     already supports this.
   - H2, normal mismatch: the HBIE free term C_h q(x) and K′ are pointwise in q,
     while the Neumann data are interpolated from vertex values that use the radial
     (or averaged) normal, not the facet normal at x. Test: give the DC solver
     per-element BC values q_e = ∇φ·n_facet (DC allows per-element data) and repeat
     the shift scan. If the default shift then converges O(h²), H2 is the cause and
     the fix belongs in how the BC is mapped to the DOFs.
   - H3, quadrature: ruled out (section 3.3).
2. Robustness of shift ≈ 0.4: perturbed icosphere (random vertex jitter re-projected
   to the sphere), cube-projected sphere (as in NumCalc), ka from 0.5 to 10, lv1–lv3.
   Find the optimum per case (scan 0.36–0.44 in steps of 0.01).
3. Decide:
   - if H2 holds: fix the BC mapping and keep 0.5;
   - if the optimum is stable near 0.4 on irregular meshes: change the default
     `shift_factor`, update the `DiscontinuousP1Mesh` docstring (it currently cites
     the Gauss points as optimal) and the test tolerances;
   - if it is mesh dependent: keep 0.5 and document BM as O(h), or look at
     separate collocation points for the CBIE and HBIE rows.
4. Acceptance: DC BM α = i/k converges ≥ ×3.5 per level (lv2 → lv3) for n = 0, 1, 2
   at ka ∈ {1, 2.748, 5, 7}, and its error is ≤ 1.5 × the direct error. Add a
   convergence-rate test to `tests/test_sphere_burton_miller.py`.

### WP2 — Continuous P1 Burton-Miller (medium) — DONE 2026-12-03

Result: optional toggle `ContinuousP1Mesh(mesh, collocation="off_node")`, shift 0.4;
the default stays `"vertex"`. The equation of each node is the mean of the equations
at the interior points of all adjacent elements (DC row assembly, continuous DOFs,
no Maue edge terms because they cancel). NumPy and numba paths; scripts in
`bem_refs/wp2/` (`proto.py`, `accept.py`).

- Sphere ka = 2.748, BM α = i/k, n = 0/1/2: lv4 1.09/2.11/8.81 % (vertex) →
  0.03/0.05/0.12 % (off-node), rate ×3.7–4. Acceptance met.
- Resonance: BM error flat (0.12/0.18/0.37 % at lv3) for ka = 3.0–3.3.
- One point per node, as in Wu et al. (2018), was rejected: up to 8 % BM error on the
  cube-projected sphere at ka = 0.5, against 0.5 % for the mean.
- Weak spot: on the jittered sphere at ka = 0.5 the BM rate is only ×2.1–2.3
  (lv3 0.65/1.11/1.35 %). See WP4 for the low-ka coupling.
- Assembly at lv4 takes 2.9 s against 0.5 s for vertex collocation.
- The field error at r = 2a converges O(h²) (lv4 0.2–0.3 %), so it is no fixed floor
  here. Relevant to WP8; the DC path was not checked.

Original plan:


Options, in order of preference:

1. **Off-node collocation (Wu et al. 2018).** Move each vertex collocation point a
   small distance into one adjacent element. The own element then has an interior
   collocation point, so the existing DC machinery applies (polar quadrature with an
   analytic principal value, Maue edge terms), with continuous connectivity. Watch
   the BC conversion: Wu et al. warn that converting data to averaged nodal normals
   introduces input errors (same issue as WP1 H2).
2. Calderón-identity evaluation of N (Langrenne et al. 2015) with nodal collocation:
   more code (needs Laplace S0 and D0 solves), keeps the current collocation.
3. Leave C-BM as is and document DC as the BM path.

Recommendation: do option 1 after WP1, since WP1 answers the same collocation-point
and normal questions. Acceptance: C BM α = i/k converges O(h²) for n = 0, 1, 2; at
lv4 (2562 nodes) n = 0 ≤ 1 % (Wu 2018 level) and n = 2 ≤ 2 %.

### WP3 — Dirichlet normal-derivative accuracy (medium, investigation first)

Hypotheses:
- H1, geometry: on a faceted (polyhedral) exterior the Dirichlet flux is singular at
  the convex edges (exterior wedge angle > π), so q converges slowly until the facets
  flatten; the field is not affected.
- H2, first-kind equation: collocation of S q = f converges one order lower
  (Atkinson Table 9.7).
- H3, measurement: DOF values at vertices are extrapolations; the C path stalls at
  ~0.9 % because one vertex value represents several facet normals.

Steps: measure at collocation points against ∇φ·n_facet (done for DC, partly
converging); run BM-Dirichlet (second-kind dominated) at small and large α; check
H1 with curved geometry (WP5) or with a smooth non-faceted test (refine only one
octant). Acceptance: either q converges O(h²) at the collocation points, or the cause
is shown to be geometric and the limitation is documented with the field-error
evidence (field error is already ~1 %).

### WP4 — Coupling parameter at low and high ka (low) — DONE 2026-12-03

Result: `solve_burton_miller(alpha="regularized")`, α = ik/(k² + μ) with
μ = (π/a)² and a the radius of the sphere of equal volume (closed meshes only). It is
the default since 2026-12-03 (before: α = 1j). Script: `bem_refs/wp4/alpha.py` (ka 0.1–10, three sphere
meshes, worst error of n = 0, 1, 2).

- α = i/k exceeds 1.5 × direct only for off-node continuous P1 on irregular meshes:
  jittered sphere lv3 2.25 % against 0.64 % direct at ka = 0.1, cube sphere 1.21 %
  against 0.46 %. DC (lv2) is within the limit with i/k.
- The regularized α stays within 1.5 × direct everywhere in the sweep, and the error
  is flat across the resonances.
- The Duhamel factor ik/max(k², 50) is about equally good on the unit sphere.

Original plan:


- Keep α = +i/k (sign confirmed, section 2.3).
- After WP1, sweep ka ∈ [0.1, 10]. If BM error exceeds 1.5 × direct at low ka (as
  Kreuzer 2024 reports), add an optional `alpha="regularized"`:
  α = ik/(k² + μ) with μ = (first fictitious ka)² (Langrenne 2015), or the Duhamel
  factor. Acceptance: BM error ≤ 1.5 × direct for ka ∈ [0.1, 10] away from
  resonances.

### WP5 — Near-singular quadrature floor (low) — DONE 2026-12-03

Result: near elements (and the own element) use closed-form integrals of the singular
part of G, (1/R - k²R/2)/4π, plus the standard rule for the smooth remainder
(`acoustic_BEM/analytic.py`). The standard rule now has 7 points (`quad_order=7`, before
3). `evaluate_field` uses the same closed form. Scripts: `bem_refs/wp5/`.

- Error against a converged reference (ka = 2.748, Frobenius): DC S / D / Kp / NReg,
  lv3: 7e-7 / 6e-6 / 4e-6 / 4e-7; lv2 similar. Before, at lv2: 5e-4 / 2e-3 / 6e-4 /
  5e-4. Acceptance (1e-5) met for DC.
- Assembly is faster than before: DC lv3 0.43 → 0.31 s, vertex lv4 0.44 → 0.38 s,
  off-node lv4 2.8 → 2.4 s (the far loop was rewritten with real arithmetic).
- Near-surface field error at lv3 is 0.75 % down to r = 1.002a (before WP5: 14 %).
- Bug fixed: `permute_to_vertex` swapped vertices 1 and 2, so the Duffy rule clustered
  at the wrong corner (S off by ~1 % on those elements). Vertex direct improves (lv4
  n = 0: 0.37 → 0.27 %). Vertex BM gets slightly worse for n ≥ 1 (lv4 n = 2: 8.8 →
  10.7 %): its NReg integrals diverge logarithmically at the vertices, so their value
  depends on the quadrature. Use `collocation="off_node"` for BM.
- Bug fixed: `box_mesh` produced inward normals on two of the six faces.
- The raw operator "N" still uses the Telles rule.

Original plan:


- DC D matrix differs by ~3e-3 from a 40-point Telles reference (10-point rule, near
  elements next to the interior collocation points). Invisible today, but NumCalc
  (2024) shows quadrature can reverse convergence on fine meshes.
- Options: adaptive Telles order by distance/size ratio, or element subdivision
  (NumCalc's r/√A < 1.3 rule). Include the Telles singular-point mapping fix
  (u* = ξ* + η*, v* = η*/(ξ* + η*)) here.
- Acceptance: matrix error ≤ 1e-5 relative to a converged reference for S, D, Kp and
  NReg on lv2 and lv3, at the same or better assembly time.

### WP6 — Curved (superparametric) geometry (optional)

Quadratic geometry with P1 DC field, as in Marburg (2016). Literature says linear
geometry is enough in practice (Preuss 2022) and, for P1 fields, the geometric error
is the same order O(h²) as the interpolation error, so there is no rate gain. Use it
only if WP3 needs it to separate the geometric error.

### WP8 — DC field-evaluation floor (new, low) — DONE 2026-12-03

Result: there is no floor. Scripts in
`bem_refs/wp8/` (`field.py`, `near.py`). DC BM, ka = 2.748, n = 0/1/2:

- The field error at r = 2a converges O(h²): lv1 11.1/10.9/17.9 %, lv2 2.9/2.9/4.8 %,
  lv3 0.73/0.74/1.24 %. It is the same at r = 10a.
- Cause: geometry. The flat facets lie inside the sphere, so the mesh encloses too
  little volume. The error stays with exact boundary data (lv3 0.85/0.73/1.30 %).
  Scaling the mesh to the volume of the sphere gives 0.12/0.18/0.78 % at lv3.
- Quadrature is not the cause: orders 3 and 7 agree to 0.001 % at lv3.

Fixed: `evaluate_field` had no near-singular quadrature. It now uses the Telles rule on
near elements (`near_threshold=2.0`, 0 disables it). At lv3 (element size ~0.16a),
n = 1, the error at r = 1.05a / 1.02a / 1.01a fell from 1.9 / 13 / 38 % to
0.74 / 0.74 / 1.2 %. Closer points are still inaccurate: 4.9 % at 1.005a, 14 % at
1.002a. The WP5 Telles mapping fix gives 3.9 % and 12 % there.

Original plan:


After WP1 the DC lv3 field error at r = 2a is ~0.7 % for n = 0 and 1 with every
formulation, higher than the surface error (0.13–0.27 % for BM). Marburg & Schneider
(2003) report field errors below surface errors for P1L. Check `evaluate_field`
quadrature (`quad_order=3`) and the convergence of the field error over levels.

### WP7 — Benchmark and regression suite (with each package)

- Promote the sphere study to a pytest module (marked slow) that asserts rates and
  levels from section 2.5.
- Add: the resonance sweep near ka = π, an irregular sphere mesh, an EPW table for
  comparison with Marburg's 6–8 EPW guidance, and field errors at r = 2a.

## 5. Decisions (2026-11-30)

- Dirichlet is not needed for the thesis: WP3 is reduced to documenting the
  limitation (field error ~1 %, surface q O(h)).
- If WP1 confirms it, the DC default `shift_factor` changes from 0.5 to ~0.4.
- WP2 (off-node collocation for continuous P1) is implemented as an optional
  toggle, not as a replacement of the vertex collocation.
- Work starts with WP1.
