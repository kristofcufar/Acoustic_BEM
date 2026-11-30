"""
Unit tests: numba building blocks against their NumPy reference routines.

Each block in acoustic_BEM/numba_backend.py is a 1:1 port; results must agree
to round-off (relative tolerance 1e-13 unless noted).
"""
import numpy as np
import pytest

pytest.importorskip("numba")

from acoustic_BEM import numba_backend as nb                      # noqa: E402
from acoustic_BEM.integrators import (ElementIntegratorCollocation,  # noqa: E402
                                      p1_gradients)
from acoustic_BEM.quadrature import (barycentric_projection_batch,  # noqa: E402
                                     telles_rule_batch,
                                     _telles_cubic_batch,
                                     map_to_physical_batch_rules,
                                     standard_triangle_quad,
                                     shape_functions_P1,
                                     duffy_rule,
                                     gauss_legendre_1d)

K = 5.5
RTOL = 1e-13
MASK_ALL = nb.ops_to_mask(nb.OP_ORDER)


def rel_err(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    scale = max(np.abs(b).max(), 1e-300)
    return np.abs(a - b).max() / scale


def random_triangles(n, seed=0, scale=0.1):
    rng = np.random.default_rng(seed)
    v0 = rng.normal(size=(n, 3))
    e1 = scale * rng.normal(size=(n, 3))
    e2 = scale * rng.normal(size=(n, 3))
    nrm = np.cross(e1, e2)
    n_hat = nrm / np.linalg.norm(nrm, axis=1)[:, None]
    return v0, e1, e2, n_hat


def unit(v):
    return v / np.linalg.norm(v)


def acc_to_dict(acc, ops):
    return {op: acc[nb.OP_ORDER.index(op)] for op in ops}


# ---------------------------------------------------------------------------

def test_ops_to_mask():
    assert nb.ops_to_mask(("S",)) == 1
    assert nb.ops_to_mask(("S", "D", "Kp", "N", "NReg")) == 31
    assert nb.ops_to_mask(("Kp", "NReg")) == 20


@pytest.mark.parametrize("dist", [3.0, 0.15, 0.02])
def test_element_ops_regular_rule(dist):
    """element_ops vs fused_block with a shared rule (regular elements)."""
    v0, e1, e2, n_hat = random_triangles(20, seed=1)
    grad_N = p1_gradients(v0, e1, e2)
    xi, wr = standard_triangle_quad(7)
    Nq = shape_functions_P1(xi)
    y = v0[:, None] + xi[None, :, 0, None] * e1[:, None] + \
        xi[None, :, 1, None] * e2[:, None]
    a2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    w = wr[None] * a2[:, None]
    integ = ElementIntegratorCollocation(K)
    for i in range(len(v0)):
        c = v0[i] + (e1[i] + e2[i]) / 3
        x = c + dist * unit(np.array([0.3, -0.5, 0.8]))
        nx = unit(np.array([0.1, 0.9, -0.4]))
        ref = integ.fused_block(nb.OP_ORDER, x, nx, y[i:i + 1], w[i:i + 1],
                                Nq, n_hat[i:i + 1], grad_N[i:i + 1])
        acc = np.zeros((5, 3), np.complex128)
        nb.element_ops(MASK_ALL, K, x, nx, y[i], w[i], Nq, n_hat[i],
                       grad_N[i], acc)
        for op in nb.OP_ORDER:
            assert rel_err(acc_to_dict(acc, nb.OP_ORDER)[op],
                           ref[op][0]) < RTOL, op


def test_element_ops_mask_subset():
    """Only the requested operator rows are written."""
    v0, e1, e2, n_hat = random_triangles(1, seed=2)
    grad_N = p1_gradients(v0, e1, e2)
    xi, wr = standard_triangle_quad(3)
    Nq = shape_functions_P1(xi)
    y = v0[0] + xi[:, 0, None] * e1[0] + xi[:, 1, None] * e2[0]
    w = wr * np.linalg.norm(np.cross(e1[0], e2[0]))
    acc = np.zeros((5, 3), np.complex128)
    nb.element_ops(nb.ops_to_mask(("D", "NReg")), K, np.ones(3), n_hat[0],
                   y, w, Nq, n_hat[0], grad_N[0], acc)
    assert np.all(acc[[0, 2, 3]] == 0)
    assert np.all(acc[[1, 4]] != 0)


def test_element_ops_r_zero_guard():
    """A quadrature point at x uses r = 1e-16, as fused_block does."""
    v0, e1, e2, n_hat = random_triangles(1, seed=3)
    grad_N = p1_gradients(v0, e1, e2)
    xi, wr = standard_triangle_quad(3)
    Nq = shape_functions_P1(xi)
    y = v0[0] + xi[:, 0, None] * e1[0] + xi[:, 1, None] * e2[0]
    w = wr * np.linalg.norm(np.cross(e1[0], e2[0]))
    x = y[1].copy()
    nx = unit(np.array([0.2, 0.3, 0.9]))
    integ = ElementIntegratorCollocation(K)
    ops = ("S", "D", "Kp", "NReg")
    ref = integ.fused_block(ops, x, nx, y[None], w[None], Nq, n_hat,
                            grad_N)
    acc = np.zeros((5, 3), np.complex128)
    nb.element_ops(nb.ops_to_mask(ops), K, x, nx, y, w, Nq, n_hat[0],
                   grad_N[0], acc)
    # x lies in the element plane, so D and Kp are round-off noise (~1e-17):
    # compare on the common scale of S.
    scale = np.abs(ref["S"][0]).max()
    for op in ops:
        diff = np.abs(acc_to_dict(acc, ops)[op] - ref[op][0]).max()
        assert diff / scale < RTOL, op


def test_bary_proj():
    v0, e1, e2, _ = random_triangles(50, seed=4)
    rng = np.random.default_rng(5)
    for trial in range(20):
        x = rng.normal(size=3)       # mostly outside: exercises clamping
        xs, es = barycentric_projection_batch(x, v0, e1, e2)
        for i in range(len(v0)):
            a, b = nb.bary_proj(x, v0[i], e1[i], e2[i])
            assert abs(a - xs[i]) < 1e-12 and abs(b - es[i]) < 1e-12
    # degenerate triangle
    a, b = nb.bary_proj(np.ones(3), np.zeros(3), np.zeros(3), np.zeros(3))
    assert (a, b) == (1 / 3, 1 / 3)


def test_telles_1d_incl_fallback():
    nodes, _ = gauss_legendre_1d(10)
    t0 = np.concatenate([np.linspace(0.0, 1.0, 41), [0.001, 0.999]])
    s0 = np.clip(t0, 0.1, 0.9)
    u_ref, du_ref = _telles_cubic_batch(nodes, t0, s0)
    fallback = np.all(du_ref == 1.0, axis=1)
    assert fallback.any() and not fallback.all(), \
        "test grid must cover both branches"
    u = np.empty(10)
    du = np.empty(10)
    for i in range(len(t0)):
        nb.telles_1d(nodes, t0[i], s0[i], u, du)
        assert np.abs(u - u_ref[i]).max() < 1e-13, t0[i]
        assert np.abs(du - du_ref[i]).max() < 1e-12, t0[i]


def test_telles_rule():
    v0, e1, e2, _ = random_triangles(30, seed=6)
    nodes, wg = gauss_legendre_1d(10)
    rng = np.random.default_rng(7)
    tmp = np.empty((4, 10))
    y = np.empty((100, 3))
    w = np.empty(100)
    N = np.empty((100, 3))
    for trial in range(5):
        x = v0.mean(0) + 0.3 * rng.normal(size=3)
        xs, es = barycentric_projection_batch(x, v0, e1, e2)
        xi_eta, wr = telles_rule_batch(xs, es, n_leg=10)
        y_ref, w_ref, N_ref = map_to_physical_batch_rules(xi_eta, v0, e1, e2,
                                                          wr)
        for i in range(len(v0)):
            # place x near element i
            xi_ = v0[i] + 0.2 * e1[i] + 0.3 * e2[i] + 0.01 * rng.normal(size=3)
            xs1, es1 = barycentric_projection_batch(xi_, v0[i:i + 1],
                                                    e1[i:i + 1], e2[i:i + 1])
            xe1, wr1 = telles_rule_batch(xs1, es1, n_leg=10)
            yr, wrr, Nr = map_to_physical_batch_rules(xe1, v0[i:i + 1],
                                                      e1[i:i + 1],
                                                      e2[i:i + 1], wr1)
            a2 = nb.triangle_area2(e1[i], e2[i])
            nb.telles_rule(xi_, v0[i], e1[i], e2[i], a2, nodes, wg, tmp,
                           y, w, N)
            assert rel_err(y, yr[0]) < RTOL
            assert rel_err(w, wrr[0]) < 1e-12
            assert rel_err(N, Nr[0]) < 1e-12
            # far point (batch computed above)
            nb.telles_rule(x, v0[i], e1[i], e2[i], a2, nodes, wg, tmp,
                           y, w, N)
            assert rel_err(y, y_ref[i]) < RTOL
            assert rel_err(w, w_ref[i]) < 1e-12
            assert rel_err(N, N_ref[i]) < 1e-12


def test_map_rule_duffy():
    v0, e1, e2, _ = random_triangles(10, seed=8)
    y = np.empty((100, 3))
    w = np.empty(100)
    N = np.empty((100, 3))
    for loc in range(3):
        xi_eta, wr = duffy_rule(n_leg=10, sing_vert_int=loc)
        K_ = len(v0)
        y_ref, w_ref, N_ref = map_to_physical_batch_rules(
            np.broadcast_to(xi_eta, (K_,) + xi_eta.shape), v0, e1, e2,
            np.broadcast_to(wr, (K_,) + wr.shape))
        for i in range(K_):
            nb.map_rule(xi_eta, wr, v0[i], e1[i], e2[i],
                        nb.triangle_area2(e1[i], e2[i]), y, w, N)
            assert rel_err(y, y_ref[i]) < RTOL
            assert rel_err(w, w_ref[i]) < RTOL
            assert rel_err(N, N_ref[i]) < RTOL


@pytest.mark.parametrize("bary", [(1 / 3, 1 / 3), (1 / 6, 1 / 6),
                                  (2 / 3, 1 / 6), (0.05, 0.9),
                                  (0.5, 0.0)])   # last: x on an edge
def test_own_element(bary):
    v0, e1, e2, _ = random_triangles(8, seed=9)
    grad_N = p1_gradients(v0, e1, e2)
    t_nodes, t_w = gauss_legendre_1d(12)
    integ = ElementIntegratorCollocation(K)
    for i in range(len(v0)):
        x = v0[i] + bary[0] * e1[i] + bary[1] * e2[i]
        ref = integ.own_element_ops(("S", "D", "Kp", "NReg"), x,
                                    v0[i], e1[i], e2[i])
        acc = np.zeros((5, 3), np.complex128)
        nb.own_element(MASK_ALL, K, x, v0[i], e1[i], e2[i], grad_N[i],
                       t_nodes, t_w, t_nodes, t_w, acc)
        assert rel_err(acc[nb.I_S], ref["S"][0]) < RTOL
        assert rel_err(acc[nb.I_NREG], ref["NReg"][0]) < RTOL
        assert np.all(acc[[nb.I_D, nb.I_KP, nb.I_N]] == 0)


@pytest.mark.parametrize("dist", [0.3, 0.03, 0.003])
def test_maue_edge_near(dist):
    v0, e1, e2, n_hat = random_triangles(15, seed=10)
    g_s, g_w = gauss_legendre_1d(10)
    integ = ElementIntegratorCollocation(K)
    rng = np.random.default_rng(11)
    for i in range(len(v0)):
        x = v0[i] + 0.3 * e1[i] + 0.4 * e2[i] + dist * rng.normal(size=3)
        nx = unit(rng.normal(size=3))
        ref = integ.maue_edge_terms(x, nx, v0[i:i + 1], e1[i:i + 1],
                                    e2[i:i + 1], near=True, n_gauss=10)[0]
        out = np.zeros(3, np.complex128)
        nb.maue_edge_near(K, x, nx, v0[i], e1[i], e2[i], g_s, g_w, out)
        assert rel_err(out, ref) < RTOL


def test_edge_regular_row_and_scatter():
    """Unique-edge pass + scatter vs DiscontinuousAssembler._edge_regular_all."""
    from acoustic_BEM import (Body, Field, Mesh, DiscontinuousP1Mesh)
    from acoustic_BEM.matrix_assembly import DiscontinuousAssembler
    from tests.test_sphere_burton_miller import icosphere

    V, F = icosphere(1)
    m = Mesh(Body(V, F, np.ones(len(V), complex), None, frequency=300.0),
             None, Field())
    asm = DiscontinuousAssembler(DiscontinuousP1Mesh(m),
                                 ElementIntegratorCollocation(m.k))
    em = asm.element_mesh
    E = np.empty((asm._eu_t.shape[0], 2), np.complex128)
    for row in range(0, em.get_num_collocation_points(), 7):
        x = em.collocation_points[row]
        nx = em.collocation_normals[row]
        ref = asm._edge_regular_all(x, nx)
        nb.edge_regular_row(m.k, x, nx, asm._eu_t, asm._eu_y, asm._eu_c,
                            asm._eu_wL, asm._eu_s, E)
        out = np.zeros((asm.num_elements, 3), np.complex128)
        for el in range(asm.num_elements):
            nb.edge_scatter(E, asm._edge_id, asm._edge_sign,
                            asm._edge_first, el, out[el])
        assert rel_err(out, ref) < RTOL


# ---------------------------------------------------------------------------
# Full discontinuous row kernel vs DiscontinuousAssembler (NumPy path)
# ---------------------------------------------------------------------------

def _dc_assembler(levels, strategy, maue):
    import warnings
    from acoustic_BEM import Body, Field, Mesh, DiscontinuousP1Mesh
    from acoustic_BEM.matrix_assembly import DiscontinuousAssembler
    from tests.test_sphere_burton_miller import icosphere

    V, F = icosphere(levels)
    m = Mesh(Body(V, F, np.ones(len(V), complex), None, frequency=300.0),
             None, Field())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # centroid: overdetermined
        em = DiscontinuousP1Mesh(m, collocation_strategy=strategy)
    return DiscontinuousAssembler(em, ElementIntegratorCollocation(m.k),
                                  maue_edge_terms=maue, backend="numpy")


@pytest.mark.parametrize("strategy,maue", [("interior_shifted", True),
                                           ("interior_shifted", False),
                                           ("centroid", True),
                                           ("vertex", True)])
def test_assemble_dc_matches_numpy(strategy, maue):
    asm = _dc_assembler(1, strategy, maue)
    with np.errstate(all="ignore"):
        ref = asm.assemble_many(nb.OP_ORDER, verbose=False)
    got = nb.assemble_dc(asm, nb.OP_ORDER)
    keep = np.ones((asm.num_collocation, asm.num_dofs), bool)
    if strategy == "vertex":
        # x sits exactly on element vertices. The graded Maue edge rule then
        # takes sub-intervals of length ~1e-17 next to r ~ 1e-17, and both
        # paths return round-off garbage (the strategy is unusable anyway,
        # see PERFORMANCE_PLAN.md section 8). Skip NReg entries of elements
        # that touch x.
        m = asm.mesh
        verts = np.stack([m.v0, m.v0 + m.e1, m.v0 + m.e2], axis=1)
        X = asm.element_mesh.collocation_points
        dmin = np.linalg.norm(X[:, None, None, :] - verts[None], axis=-1
                              ).min(axis=2)                       # (R, Ne)
        keep = np.repeat(dmin > 1e-12, 3, axis=1)
    for op in nb.OP_ORDER:
        r, g = ref[op], got[op]
        assert r.shape == g.shape
        sel = keep if op == "NReg" else np.ones_like(keep)
        assert np.all(np.isfinite(g[sel])), op
        assert rel_err(g[sel], r[sel]) < 1e-12, op


def test_assemble_dc_subset_and_rows():
    """Operator subset in any order, and a partial row range."""
    asm = _dc_assembler(1, "interior_shifted", True)
    ref = asm.assemble_many(("S", "NReg"), verbose=False)
    got = nb.assemble_dc(asm, ("NReg", "S"))
    for op in ("S", "NReg"):
        assert rel_err(got[op], ref[op]) < 1e-12
    out = np.zeros((1, asm.num_collocation, asm.num_dofs), np.complex128)
    part = nb.assemble_dc(asm, ("S",), row0=10, row1=25, out=out)["S"]
    assert np.all(part[:10] == 0) and np.all(part[25:] == 0)
    assert rel_err(part[10:25], ref["S"][10:25]) < 1e-12


# ---------------------------------------------------------------------------
# Full continuous row kernel vs ContinuousAssembler (NumPy path)
# ---------------------------------------------------------------------------

def _c_assembler(levels):
    from acoustic_BEM import Body, Field, Mesh, ContinuousP1Mesh
    from acoustic_BEM.matrix_assembly import ContinuousAssembler
    from tests.test_sphere_burton_miller import icosphere

    V, F = icosphere(levels)
    m = Mesh(Body(V, F, np.ones(len(V), complex), None, frequency=300.0),
             None, Field())
    return ContinuousAssembler(ContinuousP1Mesh(m),
                               ElementIntegratorCollocation(m.k),
                               backend="numpy")


def test_assemble_c_matches_numpy():
    asm = _c_assembler(2)
    ref = asm.assemble_many(nb.OP_ORDER, verbose=False)
    got = nb.assemble_c(asm, nb.OP_ORDER)
    for op in nb.OP_ORDER:
        assert got[op].shape == ref[op].shape
        assert np.all(np.isfinite(got[op])), op
        assert rel_err(got[op], ref[op]) < 1e-12, op


def test_assemble_c_subset_and_rows():
    """Operator subsets (incl. Kp alone: no singular part) and a row range."""
    asm = _c_assembler(1)
    ref = asm.assemble_many(("S", "Kp", "NReg"), verbose=False)
    got = nb.assemble_c(asm, ("NReg", "S"))
    for op in ("S", "NReg"):
        assert rel_err(got[op], ref[op]) < 1e-12
    got = nb.assemble_c(asm, ("Kp",))
    assert rel_err(got["Kp"], ref["Kp"]) < 1e-12
    out = np.zeros((1, asm.Nn, asm.Nn), np.complex128)
    part = nb.assemble_c(asm, ("S",), row0=5, row1=17, out=out)["S"]
    assert np.all(part[:5] == 0) and np.all(part[17:] == 0)
    assert rel_err(part[5:17], ref["S"][5:17]) < 1e-12


# ---------------------------------------------------------------------------
# Parallel drivers: bit-identical to the serial ones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["DC", "DC_nomaue", "C"])
def test_parallel_matches_serial_bitwise(kind):
    if kind == "C":
        asm, fn = _c_assembler(2), nb.assemble_c
    else:
        asm = _dc_assembler(1, "interior_shifted", kind == "DC")
        fn = nb.assemble_dc
    ser = fn(asm, nb.OP_ORDER, parallel=False)
    par = fn(asm, nb.OP_ORDER, parallel=True)
    for op in nb.OP_ORDER:
        assert np.array_equal(ser[op], par[op]), op
    # partial row range: rows outside stay untouched
    R = ser["S"].shape[0]
    out = np.zeros((1,) + ser["S"].shape, np.complex128)
    part = fn(asm, ("S",), row0=3, row1=R - 4, out=out, parallel=True)["S"]
    assert np.all(part[:3] == 0) and np.all(part[R - 4:] == 0)
    assert np.array_equal(part[3:R - 4], ser["S"][3:R - 4])


# ---------------------------------------------------------------------------
# Integration: backend parameter on the assemblers
# ---------------------------------------------------------------------------

def test_backend_resolution():
    from acoustic_BEM.matrix_assembly import _resolve_backend
    assert _resolve_backend("auto") == "numba"
    assert _resolve_backend("numba") == "numba"
    assert _resolve_backend("numpy") == "numpy"
    with pytest.raises(ValueError):
        _resolve_backend("cuda")


@pytest.mark.parametrize("kind", ["DC", "C"])
@pytest.mark.parametrize("verbose", [False, True])
def test_assembler_backend_numba(kind, verbose):
    """assemble_many with backend='numba' (chunked progress, n_threads,
    cached pack, frequency change) matches the NumPy path."""
    asm = _c_assembler(1) if kind == "C" else         _dc_assembler(1, "interior_shifted", True)
    ref = asm.assemble_many(nb.OP_ORDER, verbose=False)
    asm.backend, asm.n_threads = "numba", 2
    got = asm.assemble_many(nb.OP_ORDER, verbose=verbose)
    for op in nb.OP_ORDER:
        assert rel_err(got[op], ref[op]) < 1e-12, op
    assert asm._pack is not None
    # k change reuses the pack
    pack = asm._pack
    asm.set_frequency(450.0)
    got = asm.assemble("NReg", verbose=False)
    assert asm._pack is pack
    asm.backend = "numpy"
    assert rel_err(got, asm.assemble("NReg", verbose=False)) < 1e-12
