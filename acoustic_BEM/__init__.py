"""Boundary element method for exterior acoustic problems.

Notes
-----
Conventions used in the whole package:

- φ is the complex amplitude of the sound pressure. The pressure at time t is
  Re(φ exp(-iωt)).
- q = ∂φ/∂n is the normal derivative of the pressure. A surface that vibrates
  with the normal velocity v_n has q = iωρ₀ v_n.
- Normals point out of the body, into the medium. The nodes of each triangle
  are ordered counter-clockwise, seen from the medium.
- φ and q describe the radiated or scattered field. An incident wave is not
  included: add it to φ to get the total pressure.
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
