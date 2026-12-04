import numpy as np


class TriangleSurface:
    """
    Geometry of a triangulated surface, shared by ``Body`` and ``Mesh``.

    Attributes:
        mesh_nodes (np.ndarray): Node coordinates, shape (N, 3).
        mesh_elements (np.ndarray): Connectivity, shape (M, 3).
        num_nodes, num_elements (int): N and M.
        v0, e1, e2 (np.ndarray): First vertex and the edge vectors v1 - v0
            and v2 - v0 of each triangle, shape (M, 3).
        a2 (np.ndarray): Twice the triangle areas (Jacobian), shape (M,).
        areas (np.ndarray): Triangle areas, shape (M,).
        n_hat (np.ndarray): Unit triangle normals, shape (M, 3).
        centroids (np.ndarray): Triangle centroids, shape (M, 3).
        char_length (np.ndarray): Longest edge of each triangle, shape (M,).
        node_n_hat (np.ndarray): Unit nodal normals, shape (N, 3).
    """

    def _set_surface(self, nodes: np.ndarray, elements: np.ndarray) -> None:
        """Store the surface and compute the element geometry."""
        self.mesh_nodes = nodes
        self.mesh_elements = elements
        self.num_nodes = nodes.shape[0]
        self.num_elements = elements.shape[0]

        v0, v1, v2 = (nodes[elements[:, i]] for i in range(3))
        self.v0 = v0
        self.e1 = v1 - v0
        self.e2 = v2 - v0
        cross = np.cross(self.e1, self.e2)
        self.a2 = np.linalg.norm(cross, axis=1)
        self.areas = 0.5 * self.a2
        self.n_hat = cross / (self.a2[:, None] + 1e-300)
        self.centroids = (v0 + v1 + v2) / 3.0
        self.char_length = np.maximum.reduce([
            np.linalg.norm(self.e1, axis=1),
            np.linalg.norm(self.e2, axis=1),
            np.linalg.norm(self.e1 - self.e2, axis=1)])

    def node_normals_area(self) -> None:
        """Set ``node_n_hat`` to the area-weighted nodal normals."""
        self._set_node_normals(np.repeat(self.areas[:, None], 3, axis=1))

    def node_normals_angle(self) -> None:
        """
        Set ``node_n_hat`` to the angle-weighted nodal normals.

        Each face normal is weighted by the interior angle at the vertex. This
        often gives smoother normals on irregular meshes than area weighting.
        """
        e1, e2 = self.e1, self.e2
        self._set_node_normals(np.stack([_angles(e1, e2),
                                         _angles(e2 - e1, -e1),
                                         _angles(e1 - e2, -e2)], axis=1))

    def _set_node_normals(self, weights: np.ndarray) -> None:
        """Weighted mean of the face normals; ``weights`` has shape (M, 3)."""
        normals = np.zeros((self.num_nodes, 3))
        for i in range(3):
            np.add.at(normals, self.mesh_elements[:, i],
                      self.n_hat * weights[:, i, None])
        self.node_n_hat = normals / (
            np.linalg.norm(normals, axis=1, keepdims=True) + 1e-300)


def _angles(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle between the rows of u and v."""
    un = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-300)
    vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-300)
    return np.arccos(np.clip(np.sum(un * vn, axis=1), -1.0, 1.0))


class Body(TriangleSurface):
    """One triangulated body with its boundary conditions."""

    def __init__(self,
                 mesh_nodes: np.ndarray,
                 mesh_elements: np.ndarray,
                 Neumann_BC: np.ndarray | None,
                 Dirichlet_BC: np.ndarray | None,
                 frequency: float | None = None):
        """
        Args:
            mesh_nodes (np.ndarray): Node coordinates, shape (N, 3).
            mesh_elements (np.ndarray): Connectivity, shape (M, 3).
            Neumann_BC (np.ndarray | None): Neumann data at the nodes, shape
                (N,), or vectors of shape (N, 3), which are projected onto
                the area-weighted nodal normals.
            Dirichlet_BC (np.ndarray | None): Dirichlet data at the nodes,
                shape (N,).
            frequency (float | None): Frequency in Hz. Required for the
                source object of a ``Mesh``.
        """
        self._set_surface(mesh_nodes, mesh_elements)
        self.node_normals_area()
        self.Neumann_BC = Neumann_BC
        self.Dirichlet_BC = Dirichlet_BC
        self.frequency = frequency

        if Neumann_BC is not None and Neumann_BC.ndim != 1:
            if Neumann_BC.shape != (self.num_nodes, 3):
                raise ValueError(
                    f"Neumann_BC has shape {Neumann_BC.shape}, expected "
                    f"({self.num_nodes},) or ({self.num_nodes}, 3)")
            self.Neumann_BC = np.einsum("ij,ij->i", Neumann_BC,
                                        self.node_n_hat)


class Field:
    """Properties of the acoustic medium."""

    def __init__(self, rho0: float = 1.225, c0: float = 343.0):
        """
        Args:
            rho0 (float): Density in kg/m³ (default: air).
            c0 (float): Speed of sound in m/s (default: air).
        """
        self.rho0 = rho0
        self.c0 = c0


def box_mesh(center: np.ndarray,
             size: np.ndarray,
             divisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a closed box mesh with outward normals.

    Args:
        center (np.ndarray): Center of the box, shape (3,).
        size (np.ndarray): Size of the box along each axis, shape (3,).
        divisions (int): Number of subdivisions along each triangle edge.

    Returns:
        vertices (np.ndarray): Vertex coordinates, shape (N, 3).
        elements (np.ndarray): Connectivity, shape (M, 3).
    """
    size = np.asarray(size)
    if np.any(size <= 0):
        raise ValueError("Size dimensions must be positive.")

    signs = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    vertices = np.asarray(center).reshape(3) + signs * (0.5 * size)
    elements = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                         [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                         [0, 7, 3], [0, 4, 7], [1, 2, 6], [1, 6, 5]])
    return subdivide_triangles(vertices, elements, divisions)


def subdivide_triangles(vertices: np.ndarray,
                        elements: np.ndarray,
                        divisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Split every triangle into ``divisions``² smaller triangles.

    Args:
        vertices (np.ndarray): Vertex coordinates, shape (N, 3).
        elements (np.ndarray): Connectivity, shape (M, 3).
        divisions (int): Number of divisions per edge, at least 1.

    Returns:
        new_vertices (np.ndarray): Vertex coordinates, shape (N_new, 3).
        new_elements (np.ndarray): Connectivity, shape (M_new, 3).
    """
    if not isinstance(divisions, (int, np.integer)) or divisions < 1:
        raise ValueError("divisions must be an integer of at least 1.")
    if divisions == 1:
        return vertices.copy(), elements.copy()

    n = divisions
    index = {}
    new_vertices = []
    new_elements = []

    def vertex(elem, i, j):
        # The key (corner, integer weight) is exact, so triangles that share
        # an edge also share its points.
        weights = (n - i - j, i, j)
        key = tuple(sorted((int(c), w) for c, w in zip(elem, weights) if w))
        if key not in index:
            index[key] = len(new_vertices)
            new_vertices.append(sum(w * vertices[c] for c, w in key) / n)
        return index[key]

    for elem in elements:
        for i in range(n):
            for j in range(n - i):
                a, b, c = (vertex(elem, i, j), vertex(elem, i + 1, j),
                           vertex(elem, i, j + 1))
                new_elements.append([a, b, c])
                if j < n - i - 1:
                    new_elements.append([b, vertex(elem, i + 1, j + 1), c])

    return np.array(new_vertices, dtype=float), np.array(new_elements)
