"""
Boundary Element Method for Exterior Acoustic problems
"""
from acoustic_BEM.elements import ContinuousP1Mesh, DiscontinuousP1Mesh
from acoustic_BEM.geometry import Body, Field, box_mesh
from acoustic_BEM.integrators import ElementIntegratorCollocation
from acoustic_BEM.matrix_assembly import (ContinuousAssembler,
                                          DiscontinuousAssembler)
from acoustic_BEM.mesh import Mesh
from acoustic_BEM.solve import BEMSolver

__version__ = "0.1.0"

__all__ = ["BEMSolver", "Body", "ContinuousAssembler", "ContinuousP1Mesh",
           "DiscontinuousAssembler", "DiscontinuousP1Mesh",
           "ElementIntegratorCollocation", "Field", "Mesh", "box_mesh"]
