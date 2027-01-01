"""The engine sees the rest mesh as meshes.py states it: particle mass follows the scale product.

Needs the pinned Newton (the `sim` extra); runs on the CPU device and is skipped where that Newton is not installed.
"""

import numpy as np
import pytest

from spaceai_benchmark import meshes, protocol

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")
if newton.__version__ != protocol.NEWTON_VERSION:
    pytest.skip(f"Newton {newton.__version__} is installed, the protocol pins {protocol.NEWTON_VERSION}",
                allow_module_level=True)

DENSITY = 1140.0  # tofu cards [kg/m3]


def engine_mass_kg(vertices, tets):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_soft_mesh(
        pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat(0.0, 0.0, 0.0, 1.0), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=vertices.tolist(), indices=tets.reshape(-1).tolist(), density=DENSITY,
        k_mu=1.0e4, k_lambda=1.0e5, k_damp=2.0, particle_radius=6.0e-4,
    )
    model = builder.finalize(device="cpu")
    return float(model.particle_mass.numpy().astype(np.float64).sum()), model.tet_count


@pytest.mark.parametrize("s", [(1.0, 1.0, 1.0), (0.95, 0.95, 0.95), (1.05, 1.05, 1.05), (0.95, 1.05, 1.02)])
def test_engine_mass_follows_the_scale_product(s):
    tofu = meshes.load("tofu_piece")
    v = meshes.rest_mesh(tofu, s)
    mass, tet_count = engine_mass_kg(v, tofu.tets)
    assert tet_count == len(tofu.tets)
    # The engine works on the float32 rest mesh, so it agrees within the same float32 tolerance as the volume check.
    assert mass == pytest.approx(meshes.mass_kg(tofu, s, DENSITY), rel=meshes.REL_TOL)
