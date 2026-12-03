import warnings
import numpy as np

# ============================================================================
# PERFORMANCE OPTIMIZATION: Cache Gauss-Legendre quadratures
# ============================================================================

_GAUSS_LEGENDRE_CACHE = {}

# Cache for Telles transformation coefficients
_TELLES_COEFF_CACHE = {}

def _precompute_common_quadratures():
    """
    Pre-compute common Gauss-Legendre quadratures at module import.
    
    This dramatically improves performance by avoiding repeated calls to
    np.polynomial.legendre.leggauss, which is very expensive.
    """
    common_orders = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30]
    for n in common_orders:
        points, weights = np.polynomial.legendre.leggauss(n)
        points = 0.5 * (points + 1.0)
        weights = 0.5 * weights
        _GAUSS_LEGENDRE_CACHE[n] = (
            np.asarray(points, dtype=np.float64, order='C'),
            np.asarray(weights, dtype=np.float64, order='C')
        )

# Pre-compute on module import
_precompute_common_quadratures()

# ============================================================================
# Mapping functions
# ============================================================================

def map_to_physical_triangle(xi_eta: np.ndarray,
                             v0: np.ndarray,
                             e1: np.ndarray,
                             e2: np.ndarray
                             ) -> tuple[np.ndarray, float]:
    
    """
    Map (xi,eta) in the standard reference triangle (0<=xi,eta, xi+eta<=1)
    to physical coordinates y = v0 + xi*e1 + eta*e2.

    Args:
        xi_eta (np.ndarray): Array of shape (N, 2) representing the
            quadrature points in barycentric coordinates.
        v0 (np.ndarray): Array of shape (3,) representing the first
            vertex of the triangle.
        e1 (np.ndarray): Array of shape (3,) representing the edge
            vector from v0 to v1.
        e2 (np.ndarray): Array of shape (3,) representing the edge
            vector from v0 to v2.
    
    Returns:
        y_phys (np.ndarray): Array of shape (N, 3) representing the
            quadrature points in physical coordinates.
        a2 (float): Jacobian scale (||e1×e2||), i.e. twice the *physical* 
            triangle area.
    """
    y_phys = v0[None, :] + \
            xi_eta[:, [0]] * e1[None, :] + \
            xi_eta[:, [1]] * e2[None, :]
    a2 = np.linalg.norm(np.cross(e1, e2))
    return y_phys, a2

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

def shape_function_gradients_P1() -> np.ndarray:
    """
    Compute the gradients of the P1 (linear) shape functions in the 
    reference triangle.

    Returns:
        dN_dxi (np.ndarray): Array of shape (3, 2) representing the 
            gradients of the three P1 shape functions with respect to 
            (xi, eta).
    """
    dN_dxi = np.array([[-1.0, -1.0],
                       [ 1.0,  0.0],
                       [ 0.0,  1.0]])
    return dN_dxi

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
# Refinement quadrature
# ============================================================================

def refined_triangle_quad(xi_eta: np.ndarray,
                          weights: np.ndarray,
                          ) -> tuple[np.ndarray, np.ndarray]:
    """
    Refine a single triangle into four smaller triangles and adjust the
    quadrature points and weights accordingly.

    Args:
        xi_eta (np.ndarray): Array of shape (N, 2) representing the
            quadrature points in barycentric coordinates.
        weights (np.ndarray): Array of shape (N,) representing the
            quadrature weights.

    Returns:
        xi_eta_ref (np.ndarray): Array of shape (4N, 2) representing the
            refined quadrature points in barycentric coordinates.
        w_ref (np.ndarray): Array of shape (4N,) representing the
            refined quadrature weights.
    """
    X = xi_eta
    xi  = X[:, 0]
    eta = X[:, 1]
    Wq = weights * 0.25

    X1 = np.column_stack((      0.5 * xi,            0.5 * eta))
    X2 = np.column_stack((0.5 + 0.5 * xi,            0.5 * eta))
    X3 = np.column_stack((      0.5 * xi,      0.5 + 0.5 * eta))
    X4 = np.column_stack((0.5 - 0.5 * xi, 0.5 * xi + 0.5 * eta))

    xi_eta_ref = np.vstack((X1, X2, X3, X4))
    w_ref      = np.concatenate((Wq, Wq, Wq, Wq))

    return xi_eta_ref, w_ref

def subdivide_triangle_quad(xi_eta: np.ndarray,
                            weights: np.ndarray,
                            levels: int = 1,
                            ) -> tuple[np.ndarray, np.ndarray]:
    """
    Recursively refine a triangle into smaller triangles and adjust the
    quadrature points and weights accordingly.

    Args:
        xi_eta (np.ndarray): Array of shape (N, 2) representing the
            quadrature points in barycentric coordinates.
        weights (np.ndarray): Array of shape (N,) representing the
            quadrature weights.
        levels (int, optional): Number of refinement levels. Each level
            subdivides each triangle into four smaller triangles. Default is 1.
    
    Returns:
        tuple[np.ndarray, np.ndarray]: Refined quadrature points and weights.
    """
    pts = np.asarray(xi_eta, dtype=float)
    w   = np.asarray(weights, dtype=float)

    if levels < 1:
        warnings.warn("Number of refinement levels must be at least 1. "
                      "Returning original points and weights.")
        return pts, w

    for _ in range(levels):
        pts, w = refined_triangle_quad(pts, w)

    pts = np.asarray(pts, dtype=np.float64, order='C')
    w   = np.asarray(w, dtype=np.float64, order='C')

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

# ============================================================================
# Near-singular integration: Telles transformation
# ============================================================================

def telles_rule(u_star: float,
                v_star: float | None = None,
                sing_vert_int: int = 0,
                n_leg: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate quadrature points and weights for a triangle using the Telles 
    transformation from a square.

    'The transformation is a cubic polynomial that maps the Gauss-Legendre 
    points in [0, 1] onto itself, and has zero Jacobian at the singularity
    location u_star. The parameter s0 is a reference GL point that controls
    the clustering of points around the singularity.'

    Args:
        u_star (float): u-coordinate of the singularity in the reference
            triangle (0 <= u_star <= 1).
        v_star (float | None): v-coordinate of the singularity in the reference
            triangle (0 <= v_star <= 1, u_star + v_star <= 1).
        sing_vert_int (int, optional): Vertex index (0, 1, or 2) where the
            singularity is located. Default is 0.
        n_leg (int, optional): Number of Gauss-Legendre points along one edge
            of the square. Default is 8.

    Returns:
        quad_points (np.ndarray): Array of shape (N, 2) representing the
            quadrature points in barycentric coordinates.
        quad_weights (np.ndarray): Array of shape (N,) representing the
            quadrature weights.
    """

    u_nodes, wu = gauss_legendre_1d(n_leg)
    v_nodes, wv = gauss_legendre_1d(n_leg)

    s0_u = np.clip(u_star, 0.1, 0.9)        

    u_map, du = telles_cubic_1d(u_nodes, u_star, s0_u)
    if v_star is not None:
        s0_v = np.clip(v_star, 0.1, 0.9)
        v_map, dv = telles_cubic_1d(v_nodes, v_star, s0_v)
    else:
        v_map, dv = v_nodes, np.ones_like(v_nodes)

    XI  = np.multiply.outer(u_map, (1.0 - v_map))
    ETA = np.multiply.outer(u_map, v_map)
    w   = (np.multiply.outer(wu, wv) * \
           np.multiply.outer(du, dv) * u_map[:, None]).ravel()

    pts = np.stack([XI.ravel(), ETA.ravel()], axis=1)
    if sing_vert_int != 0:
        pts = permute_to_vertex(pts, sing_vert_int)

    pts = np.asarray(pts, dtype=np.float64, order='C')
    w   = np.asarray(w, dtype=np.float64, order='C')
    
    return pts, w

# ============================================================================
# Helper functions
# ============================================================================

def gauss_legendre_1d(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the Gauss-Legendre quadrature points and weights on [0, 1].
    
    Results are cached for performance. Common orders (1-30) are pre-computed
    at module import time.

    Args:
        n (int): Number of quadrature points.

    Returns:
        points (np.ndarray): Array of shape (n,) representing the quadrature 
            points on [0, 1].
        weights (np.ndarray): Array of shape (n,) representing the quadrature 
            weights (sum(weights) = 1).
    """
    
    if n < 1:
        raise ValueError("Number of quadrature points must be at least 1.")
    
    # Check cache first (includes pre-computed common orders)
    if n in _GAUSS_LEGENDRE_CACHE:
        points, weights = _GAUSS_LEGENDRE_CACHE[n]
        # Return copies to prevent accidental mutation
        return points.copy(), weights.copy()
    
    # Fallback: compute on-demand for uncommon orders
    points, weights = np.polynomial.legendre.leggauss(n)
    points = 0.5 * (points + 1.0)
    weights = 0.5 * weights
    
    # Cache for future use
    _GAUSS_LEGENDRE_CACHE[n] = (
        np.asarray(points, dtype=np.float64, order='C'),
        np.asarray(weights, dtype=np.float64, order='C')
    )
    
    return points.copy(), weights.copy()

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
    
# Cache for Telles transformation coefficients
_TELLES_COEFF_CACHE = {}

def _get_telles_coefficients(t0: float, s0: float = 0.5) -> tuple[float, float, float] | None:
    """
    Compute or retrieve cached Telles transformation coefficients.
    
    The transformation is: u_telles = a*u³ + b*u² + c*u
    
    Args:
        t0: Singularity location in [0,1]
        s0: Reference point (default 0.5)
        
    Returns:
        (a, b, c) coefficients, or None if singular
    """
    # Round to avoid floating point key issues
    key = (round(t0, 6), round(s0, 6))
    
    if key in _TELLES_COEFF_CACHE:
        return _TELLES_COEFF_CACHE[key]
    
    # Pre-compute matrix (constant for given s0)
    s0_2 = s0 * s0
    s0_3 = s0_2 * s0
    
    # Use analytical inverse instead of np.linalg.solve (faster)
    # M = [[1, 1, 1], [s0³, s0², s0], [3s0², 2s0, 1]]
    # For this specific matrix structure, we can compute inverse analytically
    det = 2*s0_3 - 3*s0_2 + 1
    
    if abs(det) < 1e-14:
        _TELLES_COEFF_CACHE[key] = None
        return None
    
    # Solve M @ [a,b,c]^T = [1, t0, 0]^T analytically
    # Using Cramer's rule or direct inversion
    a = (t0 - s0) / (s0_3 - s0_2)
    b = (s0_3 - t0*s0) / (s0_3 - s0_2) 
    c = (t0*s0_2 - s0_2) / (s0_3 - s0_2)
    
    # Verify solution (optional, can remove for production)
    # Actually, let's use the robust solve but cache it
    M = np.array([[1.0, 1.0, 1.0],
                  [s0_3, s0_2, s0],
                  [3*s0_2, 2*s0, 1.0]])
    rhs = np.array([1.0, t0, 0.0])
    
    try:
        coeffs = np.linalg.solve(M, rhs)
        a, b, c = coeffs[0], coeffs[1], coeffs[2]
        _TELLES_COEFF_CACHE[key] = (a, b, c)
        return (a, b, c)
    except np.linalg.LinAlgError:
        _TELLES_COEFF_CACHE[key] = None
        return None

def telles_cubic_1d(u: np.ndarray,
                    t0: float,
                    s0: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply the Telles cubic transformation to the 1D Gauss-Legendre points.
    Fallback to original points if the transformation matrix is singular.
    
    Uses cached transformation coefficients for performance.

    Args:
        u (np.ndarray): Array of shape (N,) representing the Gauss-Legendre 
            points in [0, 1].
        t0 (float): Location of the singularity in [0, 1].
        s0 (float, optional): Reference GL point for clustering. Default is 
            0.5.

    Returns:
        u_telles (np.ndarray): Array of shape (N,) representing the 
            transformed points.
        du_telles_du (np.ndarray): Array of shape (N,) representing the 
            derivative of the transformation with respect to u.
    """
    
    # Get cached coefficients
    coeffs = _get_telles_coefficients(t0, s0)
    
    if coeffs is None:
        return u.copy(), np.ones_like(u)
    
    a, b, c = coeffs
    
    # Vectorized polynomial evaluation
    u_telles = a * u**3 + b * u**2 + c * u
    du_telles_du = 3 * a * u**2 + 2 * b * u + c

    if np.any(du_telles_du <= 0):
        return u.copy(), np.ones_like(u)

    return u_telles, du_telles_du

def barycentric_projection(x: np.ndarray,
                           v0: np.ndarray,
                           e1: np.ndarray,
                           e2: np.ndarray,
                           clamp: bool = True,
                           ) -> tuple[float, float]:
    """
    Project point x onto the plane of the triangle (v0, v0+e1, v0+e2)
    and express it in reference barycentric-like coords (xi, eta).
    
    Optimized version using pre-computed metric tensor.

    Returns:
        (xi, eta) with xi, eta >= 0 and xi + eta <= 1 if clamp=True.
        If the 2x2 metric is singular/near-singular, returns (1/3, 1/3).
    """
    b = x - v0
    
    # Pre-compute metric components (dot products)
    g11 = np.dot(e1, e1)
    g12 = np.dot(e1, e2)
    g22 = np.dot(e2, e2)
    
    det = g11 * g22 - g12 * g12
    
    if abs(det) < 1e-14:
        return (1.0/3.0, 1.0/3.0)
    
    # Compute RHS
    r1 = np.dot(b, e1)
    r2 = np.dot(b, e2)
    
    # Solve using analytical inverse (faster than np.linalg.solve for 2x2)
    inv_det = 1.0 / det
    xi = inv_det * (g22 * r1 - g12 * r2)
    eta = inv_det * (-g12 * r1 + g11 * r2)

    if clamp:
        xi = max(0.0, xi)
        eta = max(0.0, eta)
        s = xi + eta
        if s > 1.0 and s > 0.0:
            xi /= s
            eta /= s

    return float(xi), float(eta)

def polar_triangle_quad(x: np.ndarray,
                        v0: np.ndarray,
                        e1: np.ndarray,
                        e2: np.ndarray,
                        n_theta: int = 12,
                        n_r: int = 12) -> dict:
    """
    Polar quadrature on a flat triangle around an interior point x.

    The triangle is split into three sub-triangles (x, v_a, v_b), one per
    edge. Each is parametrised by the angle θ (measured from the foot of the
    perpendicular from x to the edge) and the radius ρ ∈ [0, R(θ)], with
    R(θ) = h / cos θ. The area element ρ dρ dθ removes a 1/r singularity at
    x. The angular data are returned as well, so that the Cauchy principal
    value of 1/r² kernels can be evaluated analytically along each ray.

    Args:
        x (np.ndarray): Point inside the triangle (on its plane), shape (3,).
        v0, e1, e2 (np.ndarray): Triangle vertex and edge vectors, shape (3,).
        n_theta (int): Gauss points in θ per sub-triangle.
        n_r (int): Gauss points in ρ per ray.

    Returns:
        dict with keys
            "y"      : (Q, 3) physical quadrature points,
            "w"      : (Q,) weights including the Jacobian ρ,
            "rho"    : (Q,) distance |y - x|,
            "e_hat"  : (Q, 3) unit vector (y - x)/|y - x|,
            "xi_eta" : (Q, 2) reference coordinates of y,
            "theta_e": (T, 3) ray directions ê(θ) for the angular rule,
            "theta_R": (T,) ray lengths R(θ),
            "theta_w": (T,) angular weights (sum = 2π).
    """
    verts = np.array([v0, v0 + e1, v0 + e2])
    t_nodes, t_w = gauss_legendre_1d(n_theta)
    r_nodes, r_w = gauss_legendre_1d(n_r)

    ys, ws, rhos, es = [], [], [], []
    th_e, th_R, th_w = [], [], []
    for a in range(3):
        va, vb = verts[a], verts[(a + 1) % 3]
        d = vb - va
        L = np.linalg.norm(d)
        t = d / L
        p = va + np.dot(x - va, t) * t
        h = np.linalg.norm(p - x)
        if h < 1e-14 * L:
            continue  # x lies on this edge: sub-triangle has zero area
        u = (p - x) / h
        alpha_a = np.arctan2(np.dot(va - p, t), h)
        alpha_b = np.arctan2(np.dot(vb - p, t), h)
        span = alpha_b - alpha_a
        theta = alpha_a + span * t_nodes
        wt = abs(span) * t_w
        e_theta = (np.cos(theta)[:, None] * u[None, :]
                   + np.sin(theta)[:, None] * t[None, :])
        R = h / np.cos(theta)

        rho = R[:, None] * r_nodes[None, :]
        w = (wt * R)[:, None] * r_w[None, :] * rho
        y = x[None, None, :] + rho[:, :, None] * e_theta[:, None, :]

        ys.append(y.reshape(-1, 3))
        ws.append(w.ravel())
        rhos.append(rho.ravel())
        es.append(np.repeat(e_theta, n_r, axis=0))
        th_e.append(e_theta)
        th_R.append(R)
        th_w.append(wt)

    y = np.concatenate(ys)
    # reference coordinates of y in (v0, e1, e2)
    g11, g12, g22 = np.dot(e1, e1), np.dot(e1, e2), np.dot(e2, e2)
    det = g11 * g22 - g12 * g12
    b = y - v0
    r1, r2 = b @ e1, b @ e2
    xi_eta = np.stack([(g22 * r1 - g12 * r2) / det,
                       (-g12 * r1 + g11 * r2) / det], axis=1)

    return {"y": y,
            "w": np.concatenate(ws),
            "rho": np.concatenate(rhos),
            "e_hat": np.concatenate(es),
            "xi_eta": xi_eta,
            "theta_e": np.concatenate(th_e),
            "theta_R": np.concatenate(th_R),
            "theta_w": np.concatenate(th_w)}



# ============================================================================
# Batched rules (one call per collocation row)
# ============================================================================

def barycentric_projection_batch(x: np.ndarray,
                                 v0: np.ndarray,
                                 e1: np.ndarray,
                                 e2: np.ndarray) -> tuple[np.ndarray,
                                                          np.ndarray]:
    """
    Vectorised version of :func:`barycentric_projection` (clamp=True).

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
    bad = np.abs(det) < 1e-14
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
    Vectorised :func:`telles_cubic_1d` for K singularity positions.

    Args:
        u (np.ndarray): Gauss-Legendre points on [0, 1], shape (n,).
        t0, s0 (np.ndarray): Singularity and reference positions, shape (K,).

    Returns:
        (u_map, du): Arrays of shape (K, n). Falls back to the identity map
        where the cubic is not monotone (as the scalar version does).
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
    Vectorised :func:`telles_rule` (sing_vert_int = 0) for K elements.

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
