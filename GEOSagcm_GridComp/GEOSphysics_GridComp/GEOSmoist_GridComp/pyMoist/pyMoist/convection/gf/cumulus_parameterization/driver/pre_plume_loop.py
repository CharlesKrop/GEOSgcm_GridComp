from ndsl import NDSLRuntime, StencilFactory, QuantityFactory

from pyMoist.convection.gf.config import GF2020Config
from pyMoist.convection.gf.locals import GF2020Locals
from pyMoist.convection.gf.state import GF2020State
from pyMoist.convection.gf.cumulus_parameterization.cup_environment import (
    compute_cup_environment,
    prepare_cup_cloud_levels,
    compute_cup_cloud_derived_fields,
)
from pyMoist.saturation_tables import get_saturation_vapor_pressure_table


class CumulusParameterizationPrePlumeLoop(NDSLRuntime):
    """GF2020_DRV setup and first CUP_gf environmental thermodynamics."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GF2020Config,
        state: GF2020State,
        locals: GF2020Locals,
    ) -> None:
        super().__init__(stencil_factory)
        self._config = config
        self._state = state
        self._locals = locals

        saturation_tables = get_saturation_vapor_pressure_table(stencil_factory)
        self._esx = saturation_tables.esx

        from ndsl.constants import I_DIM, J_DIM, K_DIM

        self._compute_environment = stencil_factory.from_dims_halo(
            func=compute_cup_environment,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._prepare_cloud_levels = stencil_factory.from_dims_halo(
            func=prepare_cup_cloud_levels,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._compute_cloud_derived_fields = stencil_factory.from_dims_halo(
            func=compute_cup_cloud_derived_fields,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

    def __call__(self) -> None:
        self._compute_environment(
            temperature=self._state.temperature,
            vapor=self._state.vapor,
            height=self._locals.gf_height,
            pressure=self._locals.gf_pressure,
            saturation_mixing_ratio=self._locals.saturation_mixing_ratio,
            moist_static_energy=self._locals.moist_static_energy,
            saturated_moist_static_energy=self._locals.saturated_moist_static_energy,
            esx=self._esx,
            gravity=self._config.gravity,
            specific_heat_dry_air=self._config.specific_heat_dry_air,
            latent_heat_vaporization=self._config.latent_heat_vaporization,
            minimum_saturation_mixing_ratio=self._config.minimum_saturation_mixing_ratio,
            max_saturation_mixing_ratio=self._config.max_saturation_mixing_ratio,
        )
        self._prepare_cloud_levels(
            temperature=self._state.temperature,
            vapor=self._state.vapor,
            height=self._locals.gf_height,
            pressure=self._locals.gf_pressure,
            surface_pressure=self._state.surface_pressure,
            cloud_temperature=self._locals.cloud_temperature,
            cloud_mixing_ratio=self._locals.cloud_mixing_ratio,
            cloud_height=self._locals.cloud_height,
            cloud_pressure=self._locals.cloud_pressure,
            gravity=self._config.gravity,
            specific_heat_dry_air=self._config.specific_heat_dry_air,
        )
        self._compute_cloud_derived_fields(
            cloud_temperature=self._locals.cloud_temperature,
            cloud_mixing_ratio=self._locals.cloud_mixing_ratio,
            cloud_height=self._locals.cloud_height,
            cloud_pressure=self._locals.cloud_pressure,
            cloud_saturation_mixing_ratio=self._locals.cloud_saturation_mixing_ratio,
            cloud_moist_static_energy=self._locals.cloud_moist_static_energy,
            cloud_saturated_moist_static_energy=self._locals.cloud_saturated_moist_static_energy,
            cloud_gamma=self._locals.cloud_gamma,
            esx=self._esx,
            gravity=self._config.gravity,
            specific_heat_dry_air=self._config.specific_heat_dry_air,
            latent_heat_vaporization=self._config.latent_heat_vaporization,
            gas_constant_water_vapor=self._config.gas_constant_water_vapor,
        )
