"""
Discontinuous P1 (linear) elements.

Each element has its own DOFs, even where they coincide geometrically. This
helps at edges and corners and for the Burton-Miller formulation.
"""
import numpy as np

from acoustic_BEM.mesh import Mesh


class DiscontinuousP1Mesh:
    """
    Discontinuous P1 element mesh: 3 DOFs per element at its vertices, and 3
    collocation points in its interior. Element e owns the DOFs and the
    collocation points 3*e, 3*e + 1 and 3*e + 2.

    Attributes:
        mesh (Mesh): Underlying geometric mesh.
        num_elements (int): Number of elements M.
        num_dofs (int): Number of degrees of freedom (3M).
        dof_coordinates (np.ndarray): DOF coordinates, shape (3M, 3).
        collocation_points (np.ndarray): Collocation points, shape (3M, 3).
        collocation_normals (np.ndarray): Element normals there, (3M, 3).
        element_to_dof (np.ndarray): DOF indices of each element, (M, 3).
    """

    def __init__(self, base_mesh: Mesh, shift_factor: float = 0.4):
        """
        Args:
            base_mesh (Mesh): Geometric mesh.
            shift_factor (float): How far the collocation points are shifted
                from the vertices toward the centroid (0.0 = at vertex,
                1.0 = at centroid). The collocation point of vertex j has
                barycentric coordinate 1 - 2α/3 for j and α/3 for the others.
                Default 0.4 makes Burton-Miller converge O(h²) on the
                sphere (ka = 0.5-7, regular and irregular meshes); with 0.5
                (3-point Gauss positions (2/3, 1/6, 1/6), optimal for the
                CBIE alone per Marburg & Schneider, J. Comput. Acoust. 11,
                2003) the hypersingular rows leave an O(h) error and BM
                converges only O(h). The optimum is sharp: 0.35 and 0.45
                are already O(h) again. The direct CBIE is O(h²) for any
                shift.
        """
        self.mesh = base_mesh
        self.shift_factor = shift_factor
        self.num_elements = base_mesh.num_elements
        self.num_dofs = 3 * self.num_elements
        self.element_to_dof = np.arange(self.num_dofs).reshape(-1, 3)

        vertices = base_mesh.mesh_nodes[base_mesh.mesh_elements]   # (M, 3, 3)
        self.dof_coordinates = vertices.reshape(-1, 3)
        self.collocation_points = (
            (1.0 - shift_factor) * vertices
            + shift_factor * base_mesh.centroids[:, None, :]).reshape(-1, 3)
        self.collocation_normals = np.repeat(base_mesh.n_hat, 3, axis=0)

    def collocation_shape_functions(self) -> np.ndarray:
        """
        P1 shape functions at the collocation points of an element.

        Returns:
            np.ndarray: N_j(x_i), shape (3, 3), the same for all elements.
        """
        return ((1.0 - self.shift_factor) * np.eye(3)
                + self.shift_factor / 3.0)

    def collocation_interpolation_matrix(self) -> np.ndarray:
        """
        Interpolation of the DOF values to the collocation points.

        The P1 field at a collocation point x_c inside element e is
        φ(x_c) = Σ_j N_j(x_c) φ_{e,j}. Free terms such as C φ(x_c) must use
        this interpolated value, not the vertex DOF.

        Returns:
            np.ndarray: Dense matrix P, shape (3M, 3M).
        """
        P = np.zeros((self.num_dofs, self.num_dofs))
        dofs = self.element_to_dof
        P[dofs[:, :, None], dofs[:, None, :]] = \
            self.collocation_shape_functions()
        return P

    def map_bc_from_geometric(self, geometric_bc: np.ndarray) -> np.ndarray:
        """
        Nodal values -> DOF values: each DOF takes the value of its vertex.

        Args:
            geometric_bc (np.ndarray): Values at the mesh nodes, shape (N,).

        Returns:
            np.ndarray: Values at the DOFs, shape (3M,).
        """
        if geometric_bc.shape[0] != self.mesh.num_nodes:
            raise ValueError(f"BC array size {geometric_bc.shape[0]} does not "
                             f"match num_nodes {self.mesh.num_nodes}")
        return geometric_bc[self.mesh.mesh_elements.ravel()]

    def map_dof_to_geometric(self, dof_solution: np.ndarray) -> np.ndarray:
        """
        DOF values -> nodal values: mean over the DOFs at each vertex.

        Args:
            dof_solution (np.ndarray): Values at the DOFs, shape (3M,).

        Returns:
            np.ndarray: Values at the mesh nodes, shape (N,).
        """
        if dof_solution.shape[0] != self.num_dofs:
            raise ValueError(f"Solution array size {dof_solution.shape[0]} "
                             f"does not match num_dofs {self.num_dofs}")
        conn = self.mesh.mesh_elements.ravel()
        total = np.zeros(self.mesh.num_nodes, dtype=dof_solution.dtype)
        np.add.at(total, conn, dof_solution)
        counts = np.bincount(conn, minlength=self.mesh.num_nodes)
        return total / np.maximum(counts, 1)

    def __repr__(self) -> str:
        return (f"DiscontinuousP1Mesh(num_elements={self.num_elements}, "
                f"num_dofs={self.num_dofs}, "
                f"shift_factor={self.shift_factor})")
