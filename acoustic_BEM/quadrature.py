from functools import lru_cache

import numpy as np

# ============================================================================
# Gauss-Legendre rule
# ============================================================================

@lru_cache(maxsize=None)
def _leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    points, weights = np.polynomial.legendre.leggauss(n)
    return 0.5 * (points + 1.0), 0.5 * weights

def gauss_legendre_1d(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Gauss-Legendre quadrature points and weights on [0, 1] (cached).

    Args:
        n (int): Number of quadrature points.

    Returns:
        points (np.ndarray): Quadrature points, shape (n,).
        weights (np.ndarray): Quadrature weights (sum = 1), shape (n,).
    """
    points, weights = _leggauss(n)
    return points.copy(), weights.copy()    # callers may modify them

# ============================================================================
# Mapping functions
# ============================================================================

def map_to_physical_triangle_batch(xi_eta: np.ndarray,
                                   v0: np.ndarray,
                                   e1: np.ndarray,
                                   e2: np.ndarray) -> tuple[np.ndarray, 
                                                            np.ndarray]:
    """
    Vectorized mapping for K triangles at once.

    Args:
        xi_eta (np.ndarray): Array of shape (Q, 2) representing the
            quadrature points in barycentric coordinates.
        v0 (np.ndarray): Array of shape (K, 3) representing the first
            vertex of each triangle.
        e1 (np.ndarray): Array of shape (K, 3) representing the edge
            vector from v0 to v1 for each triangle.
        e2 (np.ndarray): Array of shape (K, 3) representing the edge
            vector from v0 to v2 for each triangle.

    Returns:
        y (np.ndarray): Array of shape (K, Q, 3) representing the
            quadrature points in physical coordinates.
        a2 (np.ndarray): Array of shape (K,) representing the Jacobian
            scale (||e1×e2||), i.e. twice the *physical* triangle area.
    """
    xi = xi_eta[:, 0][None, :]
    eta = xi_eta[:, 1][None, :]
    y = v0[:, None, :] + \
        xi[..., None]*e1[:, None, :] + \
        eta[..., None]*e2[:, None, :]
    a2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    return y, a2

# ============================================================================
# Shape functions
# ============================================================================

def shape_functions_P1(xi_eta: np.ndarray) -> np.ndarray:
    """
    Compute the P1 (linear) shape functions at given barycentric coordinates.

    Args:
        xi_eta (np.ndarray): Array of shape (N, 2) representing the 
            barycentric coordinates (xi, eta) in the reference triangle.

    Returns:
        N (np.ndarray): Array of shape (N, 3) representing the values of 
            the three P1 shape functions at the given points.
    """
    N = np.empty((xi_eta.shape[0], 3), dtype=xi_eta.dtype)
    N[:,1] = xi_eta[:,0]
    N[:,2] = xi_eta[:,1]
    N[:,0] = 1.0 - N[:,1] - N[:,2]
    return N

# ============================================================================
# Standard quadrature rules
# ============================================================================

def standard_triangle_quad(order: int = 1,
                           ) -> tuple[np.ndarray, np.ndarray]:
    
    """
    Generate quadrature points and weights for a standard triangle.
    The standard triangle has vertices at (0,0), (1,0), and (0,1).

    Args:
        order (int, optional): Order of the quadrature. Supported orders are 
            1, 3, and 7. Default is 1.


    Returns:
        quad_points (np.ndarray): Array of shape (N, 2) representing the 
            quadrature points in barycentric coordinates.
        quad_weights (np.ndarray): Array of shape (N,) representing the 
            quadrature weights.
    """
    
    if order == 1:
        quad_points = np.array([[1/3, 1/3]])
        quad_weights = np.array([0.5])

    elif order == 3:
        quad_points = np.array([[1/6, 1/6],
                                [2/3, 1/6],
                                [1/6, 2/3]])
        quad_weights = np.array([1/6, 1/6, 1/6])

    elif order == 7:
        quad_points = np.array([[1/3, 1/3],
                                [0.0597158717, 0.4701420641],
                                [0.4701420641, 0.0597158717],
                                [0.4701420641, 0.4701420641],
                                [0.7974269853, 0.1012865073],
                                [0.1012865073, 0.7974269853],
                                [0.1012865073, 0.1012865073]])
        quad_weights = np.array([0.225,
                                 0.1323941527,
                                 0.1323941527,
                                 0.1323941527,
                                 0.1259391805,
                                 0.1259391805,
                                 0.1259391805]) * 0.5
        
    else:
        raise ValueError("Unsupported quadrature order. Supported orders are "
                         "1, 3, and 7.")
    
    pts = np.asarray(quad_points, dtype=np.float64, order='C')
    w = np.asarray(quad_weights, dtype=np.float64, order='C')

    return pts, w

# ============================================================================
# Singular integration: Duffy transformation
# ============================================================================

def duffy_rule(n_leg: int = 8,
               sing_vert_int: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate quadrature points and weights for a triangle using the Duffy 
    transformation from a square.

    Args:
        n_leg (int, optional): Number of Gauss-Legendre points along one edge 
            of the square. The total number of quadrature points will be 
            n_leg*(n_leg+1)/2. Default is 8.
        sing_vert_int (int, optional): Vertex index (0, 1, or 2) where the
            singularity is located. Default is 0.

    Returns:
        quad_points (np.ndarray): Array of shape (N, 2) representing the 
            quadrature points in barycentric coordinates.
        quad_weights (np.ndarray): Array of shape (N,) representing the 
            quadrature weights.
    """
    
    u, wu = gauss_legendre_1d(n_leg)
    v, wv = gauss_legendre_1d(n_leg)

    # vectorized without meshgrid
    XI  = np.multiply.outer(u, (1.0 - v))
    ETA = np.multiply.outer(u, v)
    w   = (np.multiply.outer(wu, wv) * u[:, None]).ravel()

    pts = np.stack([XI.ravel(), ETA.ravel()], axis=1)
    if sing_vert_int != 0:
        pts = permute_to_vertex(pts, sing_vert_int)

    pts = np.asarray(pts, dtype=np.float64, order='C')
    w   = np.asarray(w, dtype=np.float64, order='C')

    return pts, w

def permute_to_vertex(xi_eta: np.ndarray,
                      sing_vert_int: int) -> np.ndarray:
    """
    Permute the barycentric coordinates (xi, eta) to place the singularity
    at the specified vertex.

    Args:
        xi_eta (np.ndarray): Array of shape (N, 2) representing the 
            barycentric coordinates (xi, eta).
        sing_vert_int (int): Vertex index (0, 1, or 2) where the singularity 
            is located.

    Returns:
        xi_eta_perm (np.ndarray): Array of shape (N, 2) representing the 
            permuted barycentric coordinates.
    """
    
    if sing_vert_int == 0:
        return xi_eta
    elif sing_vert_int == 1:
        xi = xi_eta[:, 0]
        eta = xi_eta[:, 1]
        xi_perm = 1.0 - xi - eta
        eta_perm = xi
        return np.column_stack([xi_perm, eta_perm])
    elif sing_vert_int == 2:
        xi = xi_eta[:, 0]
        eta = xi_eta[:, 1]
        xi_perm = eta
        eta_perm = 1.0 - xi - eta
        return np.column_stack([xi_perm, eta_perm])
    else:
        raise ValueError("sing_vert_int must be 0, 1, or 2.")
    
# ============================================================================
# Near-singular integration: Telles transformation (K elements at once)
# ============================================================================

def barycentric_projection_batch(x: np.ndarray,
                                 v0: np.ndarray,
                                 e1: np.ndarray,
                                 e2: np.ndarray) -> tuple[np.ndarray,
                                                          np.ndarray]:
    """
    Project x onto the plane of each triangle, in reference coordinates.

    Degenerate triangles give (1/3, 1/3).

    Args:
        x (np.ndarray): Point, shape (3,).
        v0, e1, e2 (np.ndarray): Triangle geometry, shape (K, 3).

    Returns:
        (xi, eta): Arrays of shape (K,), clamped to the reference triangle.
    """
    b = x[None, :] - v0
    g11 = np.einsum("ki,ki->k", e1, e1)
    g12 = np.einsum("ki,ki->k", e1, e2)
    g22 = np.einsum("ki,ki->k", e2, e2)
    det = g11 * g22 - g12 * g12
    bad = det <= 1e-14 * g11 * g22      # relative: independent of units
    det = np.where(bad, 1.0, det)
    r1 = np.einsum("ki,ki->k", b, e1)
    r2 = np.einsum("ki,ki->k", b, e2)
    xi = (g22 * r1 - g12 * r2) / det
    eta = (-g12 * r1 + g11 * r2) / det
    xi = np.maximum(xi, 0.0)
    eta = np.maximum(eta, 0.0)
    s = xi + eta
    over = s > 1.0
    xi = np.where(over, xi / np.where(over, s, 1.0), xi)
    eta = np.where(over, eta / np.where(over, s, 1.0), eta)
    xi = np.where(bad, 1.0 / 3.0, xi)
    eta = np.where(bad, 1.0 / 3.0, eta)
    return xi, eta


def _telles_cubic_batch(u: np.ndarray,
                        t0: np.ndarray,
                        s0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Telles cubic map of the Gauss points for K singularity positions.

    The cubic maps [0, 1] onto itself and has zero slope at s0, which is
    mapped to t0, so the points cluster around the singularity.

    Args:
        u (np.ndarray): Gauss-Legendre points on [0, 1], shape (n,).
        t0, s0 (np.ndarray): Singularity and reference positions, shape (K,).

    Returns:
        (u_map, du): Arrays of shape (K, n). Falls back to the identity map
        where the cubic is not monotone.
    """
    s2 = s0 * s0
    s3 = s2 * s0
    M = np.empty((len(t0), 3, 3))
    M[:, 0, :] = 1.0
    M[:, 1, 0], M[:, 1, 1], M[:, 1, 2] = s3, s2, s0
    M[:, 2, 0], M[:, 2, 1], M[:, 2, 2] = 3 * s2, 2 * s0, 1.0
    rhs = np.stack([np.ones_like(t0), t0, np.zeros_like(t0)], axis=1)
    abc = np.linalg.solve(M, rhs[..., None])[..., 0]
    a, b, c = abc[:, 0:1], abc[:, 1:2], abc[:, 2:3]
    u_map = a * u**3 + b * u**2 + c * u
    du = 3 * a * u**2 + 2 * b * u + c
    bad = np.any(du <= 0, axis=1)
    if np.any(bad):
        u_map[bad] = u
        du[bad] = 1.0
    return u_map, du


def telles_rule_batch(u_star: np.ndarray,
                      v_star: np.ndarray,
                      n_leg: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Telles rule on the reference triangle for K singularity positions.

    Args:
        u_star, v_star (np.ndarray): Singularity coordinates, shape (K,).
        n_leg (int): Gauss-Legendre points per direction.

    Returns:
        xi_eta (np.ndarray): Reference points, shape (K, n_leg², 2).
        w (np.ndarray): Reference weights, shape (K, n_leg²).
    """
    nodes, wg = gauss_legendre_1d(n_leg)
    u_map, du = _telles_cubic_batch(nodes, u_star,
                                    np.clip(u_star, 0.1, 0.9))
    v_map, dv = _telles_cubic_batch(nodes, v_star,
                                    np.clip(v_star, 0.1, 0.9))
    K = len(u_star)
    XI = u_map[:, :, None] * (1.0 - v_map[:, None, :])
    ETA = u_map[:, :, None] * v_map[:, None, :]
    w = ((wg[:, None] * wg[None, :])[None]
         * du[:, :, None] * dv[:, None, :] * u_map[:, :, None])
    xi_eta = np.stack([XI.reshape(K, -1), ETA.reshape(K, -1)], axis=-1)
    return xi_eta, w.reshape(K, -1)


def map_to_physical_batch_rules(xi_eta: np.ndarray,
                                v0: np.ndarray,
                                e1: np.ndarray,
                                e2: np.ndarray,
                                w: np.ndarray) -> tuple[np.ndarray,
                                                        np.ndarray,
                                                        np.ndarray]:
    """
    Map per-element reference rules to physical space.

    Args:
        xi_eta (np.ndarray): Reference points, shape (K, Q, 2).
        v0, e1, e2 (np.ndarray): Triangle geometry, shape (K, 3).
        w (np.ndarray): Reference weights, shape (K, Q).

    Returns:
        y (K, Q, 3) physical points, w_phys (K, Q) physical weights,
        N (K, Q, 3) P1 shape functions at the points.
    """
    xi = xi_eta[..., 0]
    eta = xi_eta[..., 1]
    y = (v0[:, None, :] + xi[..., None] * e1[:, None, :]
         + eta[..., None] * e2[:, None, :])
    a2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    N = np.stack([1.0 - xi - eta, xi, eta], axis=-1)
    return y, w * a2[:, None], N
