"""
Continuous P1 (linear) elements.

Wraps a ``Mesh`` with the same interface as the discontinuous elements.
"""
import numpy as np

from acoustic_BEM.elements.DC_p1 import DiscontinuousP1Mesh
from acoustic_BEM.mesh import Mesh


class ContinuousP1Mesh:
    """
    Continuous P1 element mesh: one DOF per mesh node, shared by the adjacent
    elements.

    Attributes:
        mesh (Mesh): Underlying geometric mesh.
        num_dofs (int): Number of degrees of freedom (= number of nodes N).
        dof_coordinates (np.ndarray): DOF coordinates, shape (N, 3).
        collocation_points (np.ndarray): Collocation points, shape (N, 3), or
            (3M, 3) for "off_node".
        collocation_normals (np.ndarray): Normals at the collocation points,
            same shape.
        element_to_dof (np.ndarray): DOF indices of each element, (M, 3).
        off_node_mesh (DiscontinuousP1Mesh | None): Interior collocation
            points for "off_node"; point 3*e + j belongs to node
            ``mesh_elements[e, j]``.
    """

    def __init__(self, base_mesh: Mesh,
                 collocation: str = "vertex",
                 shift_factor: float = 0.4):
        """
        Args:
            base_mesh (Mesh): Geometric mesh.
            collocation (str): "vertex" (default) collocates at the mesh
                nodes. "off_node" replaces the equation of each node by the
                mean of the equations at interior points of all adjacent
                elements. The surface is smooth there, so Burton-Miller
                converges O(h²) instead of O(h), with the same number of
                unknowns; assembly costs about as much as for discontinuous
                elements.
            shift_factor (float): "off_node" only: shift of the interior
                points from the vertex toward the centroid (see
                ``DiscontinuousP1Mesh``). Default 0.4.
        """
        if collocation not in ("vertex", "off_node"):
            raise ValueError(f"collocation must be 'vertex' or 'off_node', "
                             f"got {collocation!r}")
        self.mesh = base_mesh
        self.collocation = collocation
        self.num_dofs = base_mesh.num_nodes
        self.dof_coordinates = base_mesh.mesh_nodes
        self.element_to_dof = base_mesh.mesh_elements

        if collocation == "off_node":
            self.off_node_mesh = DiscontinuousP1Mesh(base_mesh, shift_factor)
            self.collocation_points = self.off_node_mesh.collocation_points
            self.collocation_normals = self.off_node_mesh.collocation_normals
        else:
            self.off_node_mesh = None
            self.collocation_points = base_mesh.mesh_nodes
            self.collocation_normals = base_mesh.node_n_hat

    def collocation_interpolation_matrix(self) -> np.ndarray:
        """
        Matrix P that maps nodal values to the left-hand side of the free
        term: the identity for "vertex"; for "off_node" the field at the
        interior collocation points, averaged per node.

        Returns:
            np.ndarray: Matrix of shape (N, N).
        """
        N = self.num_dofs
        if self.off_node_mesh is None:
            return np.eye(N)
        conn = self.element_to_dof
        P = np.zeros((N, N))
        np.add.at(P, (conn[:, :, None], conn[:, None, :]),
                  self.off_node_mesh.collocation_shape_functions())
        return P / np.bincount(conn.ravel(), minlength=N)[:, None]

    def map_bc_from_geometric(self, geometric_bc: np.ndarray) -> np.ndarray:
        """Nodal values -> DOF values (the same for continuous elements)."""
        if geometric_bc.shape[0] != self.num_dofs:
            raise ValueError(f"BC array size {geometric_bc.shape[0]} does not "
                             f"match num_dofs {self.num_dofs}")
        return geometric_bc.copy()

    def map_dof_to_geometric(self, dof_solution: np.ndarray) -> np.ndarray:
        """DOF values -> nodal values (the same for continuous elements)."""
        return dof_solution.copy()

    def __repr__(self) -> str:
        return (f"ContinuousP1Mesh(num_elements={self.mesh.num_elements}, "
                f"num_dofs={self.num_dofs}, "
                f"collocation={self.collocation!r})")
