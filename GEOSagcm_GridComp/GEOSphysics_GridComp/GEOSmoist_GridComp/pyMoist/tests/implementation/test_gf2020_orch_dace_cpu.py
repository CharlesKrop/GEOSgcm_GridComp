"""Initial implementation smoke test for the from-scratch GF2020 runtime."""

import os

os.environ.setdefault("FV3_DACEMODE", "BuildAndRun")
os.environ.setdefault("NDSL_CONSTANTS", "GEOS")
os.environ.setdefault("NDSL_LITERAL_PRECISION", "32")
os.environ.setdefault("GT4PY_COMPILE_OPT_LEVEL", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from ndsl import Backend
from ndsl.boilerplate import get_factories_single_tile_orchestrated

from pyMoist.convection.gf import GF, GF2020Config, GF2020State


def test_gf2020_orch_dace_cpu_smoke() -> None:
    stencil_factory, quantity_factory = get_factories_single_tile_orchestrated(
        6,
        6,
        4,
        0,
        backend=Backend("orch:dace:cpu:KIJ"),
    )

    config = GF2020Config()
    state = GF2020State.full(quantity_factory, 0.0)
    gf = GF(stencil_factory, quantity_factory, config, state)

    gf()
