from ndsl.dsl.gt4py import PARALLEL, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ

from pyMoist.saturation_tables import (
    GlobalTable_saturation_tables,
    saturation_specific_humidity,
)


def compute_cup_environment(
    temperature: FloatField,
    vapor: FloatField,
    height: FloatField,
    pressure: FloatField,
    saturation_mixing_ratio: FloatField,
    moist_static_energy: FloatField,
    saturated_moist_static_energy: FloatField,
    esx: GlobalTable_saturation_tables,
    gravity: Float,
    specific_heat_dry_air: Float,
    latent_heat_vaporization: Float,
    minimum_saturation_mixing_ratio: Float,
    max_saturation_mixing_ratio: Float,
) -> None:
    """Environmental thermodynamics from cup_env (source lines 3752-3887).

    Uses SATUR_CALC=1, so saturation is clamped and capped exactly as the
    2020 source route.  The source z field is already supplied by GF2020_DRV;
    this stencil therefore implements the itest=-1 branch.
    """
    with computation(PARALLEL), interval(...):
        qsat, _ = saturation_specific_humidity(temperature, pressure, esx)
        qsat = max(
            minimum_saturation_mixing_ratio, min(max_saturation_mixing_ratio, qsat)
        )
        qsat = max(qsat, vapor)
        moist_static_energy = (
            gravity * height
            + specific_heat_dry_air * temperature
            + latent_heat_vaporization * vapor
        )
        saturated_moist_static_energy = (
            gravity * height
            + specific_heat_dry_air * temperature
            + latent_heat_vaporization * qsat
        )
        if moist_static_energy > saturated_moist_static_energy:
            moist_static_energy = saturated_moist_static_energy
        saturation_mixing_ratio = qsat


def prepare_cup_cloud_levels(
    temperature: FloatField,
    vapor: FloatField,
    height: FloatField,
    pressure: FloatField,
    surface_pressure: FloatFieldIJ,
    cloud_temperature: FloatField,
    cloud_mixing_ratio: FloatField,
    cloud_height: FloatField,
    cloud_pressure: FloatField,
    gravity: Float,
    specific_heat_dry_air: Float,
) -> None:
    """Prepare CLEV_GRID=1 cloud level state without read-after-write writes."""
    with computation(PARALLEL), interval(0, 1):
        cloud_height = height
        cloud_pressure = surface_pressure
        cloud_temperature = temperature
        cloud_mixing_ratio = vapor

    with computation(PARALLEL), interval(1, None):
        cloud_height = 0.5 * (height + height[0, 0, -1])
        cloud_pressure = 0.5 * (pressure + pressure[0, 0, -1])
        cloud_mixing_ratio = 0.5 * (vapor + vapor[0, 0, -1])
        cloud_temperature = (
            max(
                specific_heat_dry_air * temperature + gravity * height,
                specific_heat_dry_air * temperature[0, 0, -1]
                + gravity * height[0, 0, -1],
            )
            - gravity * cloud_height
        ) / specific_heat_dry_air


def compute_cup_cloud_derived_fields(
    cloud_temperature: FloatField,
    cloud_mixing_ratio: FloatField,
    cloud_height: FloatField,
    cloud_pressure: FloatField,
    cloud_saturation_mixing_ratio: FloatField,
    cloud_moist_static_energy: FloatField,
    cloud_saturated_moist_static_energy: FloatField,
    cloud_gamma: FloatField,
    esx: GlobalTable_saturation_tables,
    gravity: Float,
    specific_heat_dry_air: Float,
    latent_heat_vaporization: Float,
    gas_constant_water_vapor: Float,
) -> None:
    """Derive cloud saturation, static energies, and gamma after state prep."""
    with computation(PARALLEL), interval(...):
        qsat, _ = saturation_specific_humidity(cloud_temperature, cloud_pressure, esx)
        cloud_saturation_mixing_ratio = max(0.0, qsat)
        cloud_moist_static_energy = (
            specific_heat_dry_air * cloud_temperature
            + latent_heat_vaporization * cloud_mixing_ratio
            + gravity * cloud_height
        )
        cloud_saturated_moist_static_energy = (
            specific_heat_dry_air * cloud_temperature
            + latent_heat_vaporization * cloud_saturation_mixing_ratio
            + gravity * cloud_height
        )
        if cloud_moist_static_energy > cloud_saturated_moist_static_energy:
            cloud_moist_static_energy = cloud_saturated_moist_static_energy
        cloud_gamma = (
            latent_heat_vaporization
            / specific_heat_dry_air
            * latent_heat_vaporization
            / (gas_constant_water_vapor * cloud_temperature * cloud_temperature)
            * cloud_saturation_mixing_ratio
        )
