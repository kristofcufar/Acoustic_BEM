"""Helpers shared by the example notebooks."""
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
from IPython.display import Image
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from acoustic_BEM import (BEMSolver, Body, ContinuousAssembler,
                          ContinuousP1Mesh, DiscontinuousAssembler,
                          DiscontinuousP1Mesh, ElementIntegratorCollocation,
                          Field, Mesh)
from acoustic_BEM.integrators import p1_gradients
from acoustic_BEM.quadrature import duffy_rule, map_to_physical_batch_rules

DATA_DIR = Path(__file__).parent / "data"

BLUE, ORANGE, AQUA = COLORS = ("#257de0", "#f47230", "#00b894")
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"


def set_style() -> None:
    """Common matplotlib style of the notebooks."""
    plt.rcParams.update({
        "figure.dpi": 100, "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "lines.linewidth": 2, "lines.markersize": 7,
        "legend.frameon": False,
    })


def sphere_mesh(levels: int, radius: float = 1.0
                ) -> tuple[np.ndarray, np.ndarray]:
    """Sphere made from an icosahedron, with outward normals.

    Parameters
    ----------
    levels : int
        Number of refinements. Each one splits every triangle in 4.
    radius : float, default 1.0
        Radius of the sphere.

    Returns
    -------
    nodes : ndarray, shape (N, 3)
        Node coordinates.
    elements : ndarray, shape (M, 3)
        Connectivity.
    """
    t = (1 + 5**0.5) / 2
    nodes = [np.array(v, float) / np.hypot(1, t) for v in (
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    elements = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
                (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
                (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
                (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(levels):
        middle = {}

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in middle:
                p = nodes[i] + nodes[j]
                middle[key] = len(nodes)
                nodes.append(p / np.linalg.norm(p))
            return middle[key]

        split = []
        for a, b, c in elements:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            split += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        elements = split
    return radius * np.array(nodes), np.array(elements)


def exact_sphere(points: np.ndarray, k: float, n: int = 0,
                 radius: float = 1.0) -> np.ndarray:
    """Exact pressure around a sphere with ∂φ/∂n = P_n(cos θ) on its surface.

    Parameters
    ----------
    points : ndarray, shape (..., 3)
        Points on or outside the sphere.
    k : float
        Wavenumber.
    n : int, default 0
        0 is the pulsating sphere, 1 the oscillating one.
    radius : float, default 1.0
        Radius of the sphere.

    Returns
    -------
    ndarray, shape (...)
        Complex pressure.
    """
    def h(x, derivative=False):
        return (spherical_jn(n, x, derivative)
                + 1j * spherical_yn(n, x, derivative))

    r = np.linalg.norm(points, axis=-1)
    return (h(k * r) / (k * h(k * radius, True))
            * eval_legendre(n, points[..., 2] / r))


def relative_error(value: np.ndarray, exact: np.ndarray) -> float:
    """Relative error in the 2-norm."""
    return np.linalg.norm(value - exact) / np.linalg.norm(exact)


def sphere_solver(levels: int, kind: str, k: float,
                  shift_factor: float = 0.4, **options) -> BEMSolver:
    """Solver for the unit sphere with q = 1.

    Parameters
    ----------
    levels : int
        Refinement level of ``sphere_mesh``.
    kind : {"vertex", "off_node", "discontinuous"}
        Element type; the first two are continuous.
    k : float
        Wavenumber.
    shift_factor : float, default 0.4
        Shift of the interior collocation points.
    **options
        Passed to the assembler.

    Returns
    -------
    BEMSolver
        Solver for this problem.
    """
    nodes, elements = sphere_mesh(levels)
    field = Field()
    body = Body(nodes, elements, Neumann_BC=np.ones(len(nodes)),
                Dirichlet_BC=None, frequency=k * field.c0 / (2 * np.pi))
    mesh = Mesh(body, None, field)
    integrator = ElementIntegratorCollocation(mesh.k)
    if kind == "discontinuous":
        return BEMSolver(DiscontinuousAssembler(
            DiscontinuousP1Mesh(mesh, shift_factor), integrator, **options))
    return BEMSolver(ContinuousAssembler(
        ContinuousP1Mesh(mesh, kind, shift_factor), integrator, **options))


def cached(name: str, compute, params: dict, recompute: bool = False
           ) -> dict[str, np.ndarray]:
    """Result of a slow computation, stored in ``data/<name>.npz``.

    The file is used if it exists and was made with the same ``params``. It
    does not notice changes of the library: set ``recompute`` after those.

    Parameters
    ----------
    name : str
        File name without the extension.
    compute : callable
        ``compute(**params)`` returns a dict of arrays.
    params : dict
        Parameters (JSON types).
    recompute : bool, default False
        Ignore the stored file.

    Returns
    -------
    dict of str to ndarray
        Result of ``compute``.
    """
    path = DATA_DIR / f"{name}.npz"
    key = json.dumps(params, sort_keys=True)
    if path.exists() and not recompute:
        with np.load(path) as stored:
            if str(stored["params"]) == key:
                print(f"Loaded data/{path.name}")
                return {f: stored[f] for f in stored.files if f != "params"}
    print(f"Computing {name} ...")
    result = compute(**params)
    DATA_DIR.mkdir(exist_ok=True)
    np.savez_compressed(path, params=key, **result)
    return result


def plot_surface(ax, nodes: np.ndarray, elements: np.ndarray,
                 values: np.ndarray | None = None, **kwargs
                 ) -> Poly3DCollection:
    """Draw a triangle mesh on 3D axes, coloured by nodal ``values``."""
    surface = Poly3DCollection(nodes[elements], edgecolor=MUTED,
                               linewidth=0.4, **kwargs)
    if values is None:
        surface.set_facecolor("#cce3fd")
    else:
        surface.set_array(values[elements].mean(axis=1))
    ax.add_collection3d(surface)
    ax.auto_scale_xyz(*nodes.T)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return surface


def animate(fig, update, frames: int = 24, fps: int = 12,
            dpi: int = 80) -> Image:
    """Endless animation of one period, stored as animated PNG.

    Parameters
    ----------
    fig : Figure
        Figure to animate. It is closed afterwards.
    update : callable
        ``update(phase)`` changes the artists of the figure to the phase ωt,
        from 0 to 2π.
    frames : int, default 24
        Frames per period.
    fps : int, default 12
        Frames per second.
    dpi : int, default 80
        Resolution.

    Returns
    -------
    Image
        Animation for the notebook output.
    """
    for _ in range(2):              # the layout settles in the second pass
        fig.draw_without_rendering()
    fig.set_layout_engine("none")   # keep it the same in all frames

    images = []
    for i in range(frames):
        update(2 * np.pi * i / frames)
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=dpi)
        images.append(np.asarray(PIL.Image.open(buffer).convert("RGB")))
    plt.close(fig)

    # 256 colours, the same for all frames: much smaller files
    width, height = images[0].shape[1], images[0].shape[0]
    strip = PIL.Image.fromarray(np.vstack(images)).quantize(
        dither=PIL.Image.Dither.NONE)
    first, *rest = (strip.crop((0, i * height, width, (i + 1) * height))
                    for i in range(frames))
    buffer = io.BytesIO()
    first.save(buffer, format="png", save_all=True, append_images=rest,
               duration=1000 / fps, loop=0)
    return Image(data=buffer.getvalue(), format="png")


# Equilateral triangle with side 1 in the plane z = 0 (normal +z)
TRIANGLE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.75**0.5, 0.0]])


def to_triangle(xi_eta: np.ndarray) -> np.ndarray:
    """Map reference coordinates to points on ``TRIANGLE``."""
    v0, v1, v2 = TRIANGLE
    return (v0 + xi_eta[..., :1] * (v1 - v0) + xi_eta[..., 1:] * (v2 - v0))


def plot_rule(ax, xi_eta: np.ndarray, title: str = "", **kwargs) -> None:
    """Draw ``TRIANGLE`` and the points of a quadrature rule."""
    ax.fill(*TRIANGLE[:, :2].T, facecolor="#f3f3f3", edgecolor=MUTED)
    ax.plot(*to_triangle(xi_eta)[:, :2].T, "o", **{"ms": 5, **kwargs})
    ax.set(aspect="equal", title=title)
    ax.set_axis_off()


def element_integral(op: str, x: np.ndarray, rule: tuple, k: float
                     ) -> np.ndarray:
    """Integral of a boundary operator over ``TRIANGLE`` for the point x.

    Parameters
    ----------
    op : {"S", "D", "Kp", "NReg"}
        Operator. The normal at x is +z.
    x : ndarray, shape (3,)
        Point.
    rule : tuple of ndarray, shapes (Q, 2) and (Q,)
        Reference points and weights.
    k : float
        Wavenumber.

    Returns
    -------
    ndarray, shape (3,)
        One value for each P1 shape function.
    """
    v0, e1, e2 = TRIANGLE[:1], TRIANGLE[1:2] - TRIANGLE[0], TRIANGLE[2:]
    n = np.array([0.0, 0.0, 1.0])
    y, w, N = map_to_physical_batch_rules(rule[0][None], v0, e1, e2,
                                          rule[1][None])
    return ElementIntegratorCollocation(k).fused_block(
        (op,), x, n, y, w, N, n[None], p1_gradients(v0, e1, e2))[op][0]


def reference_rule(xi: float, eta: float, n: int = 200) -> tuple:
    """Very fine rule for integrands with a peak at (xi, eta).

    The triangle is split in three there, with a Duffy rule on each part.

    Parameters
    ----------
    xi, eta : float
        Reference coordinates of the peak.
    n : int, default 200
        Number of points per direction of the Duffy rules.

    Returns
    -------
    points : ndarray, shape (3n², 2)
        Reference coordinates of the points.
    weights : ndarray, shape (3n²,)
        Quadrature weights.
    """
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    peak = np.array([xi, eta])
    points, weights = duffy_rule(n)
    a = corners - peak
    b = np.roll(corners, -1, axis=0) - peak
    area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return (np.vstack([peak + points @ np.stack(ab) for ab in zip(a, b)]),
            np.concatenate([weights * s for s in area]))
