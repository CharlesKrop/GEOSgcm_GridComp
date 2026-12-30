import dataclasses

from ndsl import Local, LocalState
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Float


@dataclasses.dataclass
class GFLocals(LocalState):
    """Workspace shared by GF preprocessing, cumulus, and postprocessing."""

    edge_height_above_surface: Local = dataclasses.field(
        metadata={
            "name": "edge_height_above_surface",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    layer_height_above_surface: Local = dataclasses.field(
        metadata={
            "name": "layer_height_above_surface",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    p: Local = dataclasses.field(
        metadata={
            "name": "p",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    p_kappa: Local = dataclasses.field(
        metadata={
            "name": "p_kappa",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    th: Local = dataclasses.field(
        metadata={
            "name": "th",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    mass: Local = dataclasses.field(
        metadata={
            "name": "mass",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )
    w: Local = dataclasses.field(
        metadata={
            "name": "w",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    adjusted_area: Local = dataclasses.field(
        metadata={
            "name": "adjusted_area",
            "dims": [I_DIM, J_DIM],
            "units": "m2",
            "dtype": Float,
        }
    )
    stochastic_multiplier: Local = dataclasses.field(
        metadata={
            "name": "stochastic_multiplier",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    evaporation_sublimation: Local = dataclasses.field(
        metadata={
            "name": "evaporation_sublimation",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    precipitation_flux: Local = dataclasses.field(
        metadata={
            "name": "precipitation_flux",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
