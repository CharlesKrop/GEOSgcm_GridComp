import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import BACKWARD, FORWARD, PARALLEL, K, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ

from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.shared import mass_flux_beta_alpha, mass_flux_beta_pdf, mass_flux_peak
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, FloatFieldPlume, IntFieldIJPlume


@dataclasses.dataclass
class DowndraftLocals(LocalState):
    """Scratch for the downdraft PDF and column integrations."""

    alpha: Local = dataclasses.field(
        metadata={"name": "downdraft_alpha", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float},
    )
    beta: Local = dataclasses.field(
        metadata={"name": "downdraft_beta", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float},
    )
    peak: Local = dataclasses.field(
        metadata={"name": "downdraft_peak", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Int},
    )
    maximum: Local = dataclasses.field(
        metadata={"name": "downdraft_maximum", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float},
    )
    valid: Local = dataclasses.field(
        metadata={"name": "downdraft_valid", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Int},
    )
    evaporation_scale: Local = dataclasses.field(
        metadata={"name": "downdraft_evaporation_scale", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float},
    )
    flux: Local = dataclasses.field(
        metadata={"name": "downdraft_flux", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float},
    )
    smooth: Local = dataclasses.field(
        metadata={"name": "downdraft_smooth", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float},
    )


def _downdraft_origin(
    plume: Int,
    error: IntFieldIJPlume,
    updraft_origin: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    detrainment_level: IntFieldIJ,
    max_height: FloatFieldIJ,
    min_depth: FloatFieldIJ,
    topography: FloatFieldIJ,
    height: FloatField,
    saturation_energy: FloatField,
    height_limit: IntFieldIJ,
    downdraft_origin: IntFieldIJPlume,
) -> None:
    """Determine the downdraft origin and adjust the detrainment level.

    Args:
        plume: Plume index.
        error: Input/output column error codes by plume.
        updraft_origin: Input zero-based updraft source by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        detrainment_level: Input/output zero-based detrainment level.
        max_height: Input maximum origin height above ground [m].
        min_depth: Input minimum cloud depth [m].
        topography: Input surface elevation [m].
        height: Input cloud-level height [m], bottom to top.
        saturation_energy: Input forced saturated moist static energy [J kg-1].
        height_limit: Output zero-based upper search limit; -1 if not found.
        downdraft_origin: Output zero-based downdraft origin by plume; -1 for shallow.
    """
    from __externals__ import k_end

    with computation(FORWARD), interval(0, 1):
        height_limit = -1
        downdraft_origin[0, 0][plume] = updraft_origin[0, 0][plume]
        if error[0, 0][plume] == 0:
            top = cloud_top[0, 0][plume]
            limit = min((height.at(K=top) - topography) * 0.6 + topography, max_height + topography)
            level = 0
            found = False
            while level < k_end and not found:
                if height.at(K=level) > limit:
                    height_limit = level
                    found = True
                level += 1
            source = updraft_origin[0, 0][plume]
            best = saturation_energy.at(K=source)
            level = source + 1
            stop = max(source + 1, height_limit)
            while level <= stop:
                candidate = saturation_energy.at(K=level)
                if candidate < best:
                    best = candidate
                    downdraft_origin[0, 0][plume] = level
                level += 1
        if plume == constants.SHALLOW:
            downdraft_origin[0, 0][plume] = -1
        elif error[0, 0][plume] == 0:
            source = downdraft_origin[0, 0][plume]
            repeat = True
            while repeat:
                repeat = False
                detrainment_level = min(detrainment_level, source - 1)
                if source >= cloud_top[0, 0][plume] - 1:
                    source = cloud_top[0, 0][plume] - 2
                level = source - 1
                integral = 0.0
                stop_search = False
                while level >= 0 and not stop_search:
                    dz = height.at(K=level + 1) - height.at(K=level)
                    integral += dz * (saturation_energy.at(K=source) - saturation_energy.at(K=level))
                    if integral > 0.0:
                        source -= 1
                        if source > 4:
                            repeat = True
                        else:
                            error[0, 0][plume] = 9
                            stop_search = True
                    level -= 1
            downdraft_origin[0, 0][plume] = source
            if source <= 4:
                error[0, 0][plume] = 4
            if error[0, 0][plume] == 0:
                detrainment_level = min(detrainment_level, source - 1)
                if height.at(K=cloud_top[0, 0][plume]) - height.at(K=cloud_base[0, 0][plume]) < min_depth:
                    error[0, 0][plume] = 6


def _downdraft_pdf_parameters(
    plume: Int,
    error: IntFieldIJPlume,
    downdraft_origin: IntFieldIJPlume,
    surface_pressure: FloatFieldIJ,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    alpha: FloatFieldIJ,
    beta: FloatFieldIJ,
    valid: IntFieldIJ,
) -> None:
    """Find the beta-PDF parameters for the deep or midlevel downdraft.

    Args:
        plume: Plume index.
        height_land: Land PDF height parameter.
        height_ocean: Ocean PDF height parameter.
        error: Input column error codes by plume.
        downdraft_origin: Input zero-based downdraft origin.
        surface_pressure: Input surface pressure [hPa].
        ocean_fraction: Input ocean fraction.
        pressure: Input cloud-level pressure [hPa].
        alpha: Output first beta-PDF parameter.
        beta: Output second beta-PDF parameter.
        valid: Output mask for columns entering the PDF call.
    """

    from __externals__ import CUM_HEI_DOWN_LAND_DP, CUM_HEI_DOWN_LAND_MD, CUM_HEI_DOWN_LAND_SH, CUM_HEI_DOWN_OCEAN_DP, CUM_HEI_DOWN_OCEAN_MD, CUM_HEI_DOWN_OCEAN_SH

    with computation(FORWARD), interval(0, 1):
        height_land = 0.0
        height_ocean = 0.0
        if plume == constants.DEEP:
            height_land = CUM_HEI_DOWN_LAND_DP
            height_ocean = CUM_HEI_DOWN_OCEAN_DP
        elif plume == constants.SHALLOW:
            height_land = CUM_HEI_DOWN_LAND_SH
            height_ocean = CUM_HEI_DOWN_OCEAN_SH
        elif plume == constants.MID:
            height_land = CUM_HEI_DOWN_LAND_MD
            height_ocean = CUM_HEI_DOWN_OCEAN_MD
        alpha = 1.0
        beta = 1.0
        valid = 0
        if error[0, 0][plume] == 0:
            valid = 1
            if plume != constants.SHALLOW:
                source = downdraft_origin[0, 0][plume]
                height_fraction = (1.0 - ocean_fraction) * height_land + ocean_fraction * height_ocean
                target = height_fraction * pressure.at(K=source) + (1.0 - height_fraction) * surface_pressure
                closest = 0
                distance = abs(pressure.at(K=0) - target)
                level = 1
                while level <= source:
                    candidate = abs(pressure.at(K=level) - target)
                    if candidate < distance:
                        closest = level
                        distance = candidate
                    level += 1
                if plume == constants.DEEP:
                    beta = 2.5
                else:
                    beta = 6.5
                ratio = float(closest + 1) / float(source + 2)
                alpha = mass_flux_beta_alpha(ratio, beta)


def _downdraft_pdf(
    plume: Int,
    error: IntFieldIJPlume,
    downdraft_origin: IntFieldIJPlume,
    alpha: FloatFieldIJ,
    beta: FloatFieldIJ,
    stored_flux: FloatFieldPlume,
    flux: FloatField,
) -> None:
    """Initialize the forced mass-flux PDF for valid columns.

    Args:
        plume: Plume index.
        error: Input error code by plume.
        downdraft_origin: Input zero-based downdraft origin.
        alpha: Input first beta-PDF parameter.
        beta: Input second beta-PDF parameter.
        stored_flux: Input previously stored mass flux for error columns.
        flux: Output unnormalized mass-flux profile.
    """
    from __externals__ import k_end

    with computation(PARALLEL), interval(...):
        flux = stored_flux[0, 0, 0][plume]
        if error[0, 0][plume] == 0:
            flux = 0.0
            if plume != constants.SHALLOW and K >= 1 and K <= min(downdraft_origin[0, 0][plume] + 1, k_end - 1):
                ratio = float(K + 1) / float(downdraft_origin[0, 0][plume] + 2)
                flux = mass_flux_beta_pdf(ratio, alpha, beta)


def _smooth_downdraft_pdf(plume: Int, valid: IntFieldIJ, peak: IntFieldIJ, flux: FloatField, smooth: FloatField) -> None:
    """Smooth the rising side of the deep or midlevel mass-flux PDF.

    Args:
        plume: Plume index.
        valid: Input mask for columns entering the PDF call.
        peak: Input first maximum index of the PDF.
        flux: Input/output unnormalized PDF.
        smooth: Output temporary smoothing profile.
    """
    with computation(PARALLEL), interval(...):
        smooth = 0.0
    with computation(FORWARD), interval(1, None):
        if plume != constants.SHALLOW and valid == 1:
            if K == 1:
                smooth = 0.1 * flux
            elif K <= peak:
                smooth = 0.5 * (smooth[0, 0, -1] + flux)
    with computation(PARALLEL), interval(1, None):
        if plume != constants.SHALLOW and valid == 1 and K <= peak:
            flux = 0.5 * (smooth + flux)


def _normalize_downdraft_pdf(
    plume: Int,
    valid: IntFieldIJ,
    downdraft_origin: IntFieldIJPlume,
    maximum: FloatFieldIJ,
    error: IntFieldIJPlume,
    flux: FloatField,
    stored_flux: FloatFieldPlume,
) -> None:
    """Normalize and store the PDF, reporting a zero-profile error.

    Args:
        plume: Plume index.
        valid: Input mask for columns entering the PDF call.
        downdraft_origin: Input zero-based downdraft origin.
        maximum: Input maximum smoothed PDF value.
        error: Input/output column error codes by plume.
        flux: Input/output forced mass-flux profile.
        stored_flux: Input/output mass-flux profile by plume.
    """
    with computation(PARALLEL), interval(...):
        if valid == 1:
            if plume != constants.SHALLOW:
                if maximum <= 0.0:
                    flux = 0.0
                elif K <= downdraft_origin[0, 0][plume] + 1:
                    flux = flux / (1.0e-9 + maximum)
            stored_flux[0, 0, 0][plume] = flux
    with computation(FORWARD), interval(0, 1):
        if valid == 1 and plume != constants.SHALLOW and maximum <= 0.0:
            error[0, 0][plume] = 51


def _downdraft_lateral_exchange(
    plume: Int,
    error: IntFieldIJPlume,
    downdraft_origin: IntFieldIJPlume,
    peak: IntFieldIJ,
    momentum_factor: FloatFieldIJ,
    height: FloatField,
    flux: FloatField,
    rate: FloatField,
    detrainment_rate: FloatField,
    current_flux: FloatField,
    modified_flux: FloatField,
    forced_entrainment: FloatFieldPlume,
    forced_detrainment: FloatFieldPlume,
    entrainment: FloatField,
    detrainment: FloatField,
    momentum_entrainment: FloatField,
    momentum_detrainment: FloatField,
) -> None:
    """Calculate lateral downdraft mass exchange and momentum mixing.

    Args:
        plume: Plume index.
        error: Input error codes by plume.
        downdraft_origin: Input zero-based downdraft origin.
        peak: Input first maximum index of normalized mass flux.
        momentum_factor: Input momentum mixing coefficient.
        height: Input cloud-level height [m].
        flux: Input normalized forced mass flux.
        rate: Input/output downdraft entrainment rate [m-1].
        detrainment_rate: Output downdraft detrainment rate [m-1].
        current_flux: Output current downdraft mass flux.
        modified_flux: Input/output modified downdraft mass flux.
        forced_entrainment: Output forced entrainment by plume.
        forced_detrainment: Output forced detrainment by plume.
        entrainment: Output current entrainment.
        detrainment: Output current detrainment.
        momentum_entrainment: Output momentum entrainment.
        momentum_detrainment: Output momentum detrainment.
    """
    with computation(PARALLEL), interval(...):
        current_flux = 0.0
        detrainment_rate = 0.0
        forced_entrainment[0, 0, 0][plume] = 0.0
        forced_detrainment[0, 0, 0][plume] = 0.0
        entrainment = 0.0
        detrainment = 0.0
        momentum_entrainment = 0.0
        momentum_detrainment = 0.0
        if plume != constants.SHALLOW and error[0, 0][plume] == 0 and K < downdraft_origin[0, 0][plume]:
            detrainment_rate = rate
    with computation(FORWARD), interval(0, 1):
        if plume != constants.SHALLOW and error[0, 0][plume] == 0:
            rate = 0.0
    with computation(PARALLEL), interval(0, -1):
        if plume != constants.SHALLOW and error[0, 0][plume] == 0 and K <= downdraft_origin[0, 0][plume]:
            dz = height[0, 0, 1] - height
            if K >= peak:
                det = detrainment_rate * dz * flux[0, 0, 1]
                ent = max(0.0, flux - flux[0, 0, 1] + det)
                det = ent - flux + flux[0, 0, 1]
            else:
                ent = rate * dz * flux[0, 0, 1]
                det = max(0.0, flux[0, 0, 1] + ent - flux)
                ent = det + flux - flux[0, 0, 1]
            forced_entrainment[0, 0, 0][plume] = ent
            forced_detrainment[0, 0, 0][plume] = det
            entrainment = ent
            detrainment = det
            momentum_entrainment = ent + momentum_factor * det
            momentum_detrainment = det + momentum_factor * det
            current_flux = flux
            modified_flux = flux


def _downdraft_energy_and_momentum(
    plume: Int,
    error: IntFieldIJPlume,
    downdraft_origin: IntFieldIJPlume,
    height: FloatField,
    saturation_energy: FloatField,
    environment_energy: FloatField,
    cloud_u: FloatField,
    cloud_v: FloatField,
    environment_u: FloatField,
    environment_v: FloatField,
    flux: FloatField,
    entrainment: FloatFieldPlume,
    detrainment: FloatFieldPlume,
    momentum_entrainment: FloatField,
    momentum_detrainment: FloatField,
    energy: FloatField,
    u: FloatField,
    v: FloatField,
    buoyancy: FloatField,
) -> None:
    """Integrate downdraft moist static energy and momentum downward.

    Args:
        plume: Plume index.
        error: Input error codes by plume.
        downdraft_origin: Input zero-based downdraft origin.
        height: Input cloud-level height [m].
        saturation_energy: Input forced saturated energy [J kg-1].
        environment_energy: Input forced model-level energy [J kg-1].
        cloud_u: Input cloud-level zonal wind [m s-1].
        cloud_v: Input cloud-level meridional wind [m s-1].
        environment_u: Input model-level zonal wind [m s-1].
        environment_v: Input model-level meridional wind [m s-1].
        flux: Input forced downdraft mass flux.
        entrainment: Input forced mass entrainment by plume.
        detrainment: Input forced mass detrainment by plume.
        momentum_entrainment: Input momentum entrainment.
        momentum_detrainment: Input momentum detrainment.
        energy: Output downdraft moist static energy [J kg-1].
        u: Output downdraft zonal wind [m s-1].
        v: Output downdraft meridional wind [m s-1].
        buoyancy: Output downdraft energy excess [J kg-1].
    """
    from __externals__ import PGCON

    with computation(PARALLEL), interval(...):
        energy = saturation_energy
        u = cloud_u
        v = cloud_v
        buoyancy = 0.0
    with computation(BACKWARD), interval(0, -1):
        if plume != constants.SHALLOW and error[0, 0][plume] == 0 and K <= downdraft_origin[0, 0][plume]:
            next_flux = flux[0, 0, 1]
            ent = entrainment[0, 0, 0][plume]
            det = detrainment[0, 0, 0][plume]
            denom = next_flux - 0.5 * det + ent
            denom_u = next_flux - 0.5 * momentum_detrainment + momentum_entrainment
            if denom > 0.0 and denom_u > 0.0:
                energy = (energy[0, 0, 1] * next_flux - 0.5 * det * energy[0, 0, 1] + ent * environment_energy) / denom
                u = (
                    u[0, 0, 1] * next_flux
                    - 0.5 * momentum_detrainment * u[0, 0, 1]
                    + momentum_entrainment * environment_u
                    - PGCON * next_flux * (environment_u[0, 0, 1] - environment_u)
                ) / denom_u
                v = (
                    v[0, 0, 1] * next_flux
                    - 0.5 * momentum_detrainment * v[0, 0, 1]
                    + momentum_entrainment * environment_v
                    - PGCON * next_flux * (environment_v[0, 0, 1] - environment_v)
                ) / denom_u
                buoyancy = energy - saturation_energy
            else:
                energy = energy[0, 0, 1]
                u = u[0, 0, 1]
                v = v[0, 0, 1]


def _check_downdraft_buoyancy(
    plume: Int,
    downdraft_origin: IntFieldIJPlume,
    height: FloatField,
    buoyancy: FloatField,
    error: IntFieldIJPlume,
    integral: FloatFieldIJ,
) -> None:
    """Integrate the energy excess and reject positively buoyant downdrafts.

    Args:
        plume: Plume index.
        downdraft_origin: Input zero-based downdraft origin.
        height: Input cloud-level height [m].
        buoyancy: Input downdraft energy excess [J kg-1].
        error: Input/output column error codes by plume.
        integral: Output height-integrated downdraft buoyancy.
    """
    with computation(FORWARD), interval(0, 1):
        integral = 0.0
        if plume != constants.SHALLOW and error[0, 0][plume] == 0:
            level = downdraft_origin[0, 0][plume]
            while level >= 0:
                integral += buoyancy.at(K=level) * (height.at(K=level + 1) - height.at(K=level))
                level -= 1
            if integral > 0.0:
                error[0, 0][plume] = 7


def _downdraft_moisture(
    plume: Int,
    error: IntFieldIJPlume,
    downdraft_origin: IntFieldIJPlume,
    flux: FloatField,
    energy: FloatField,
    saturation_energy: FloatField,
    saturation_vapor: FloatField,
    cloud_vapor: FloatField,
    environment_vapor: FloatField,
    gamma: FloatField,
    entrainment: FloatFieldPlume,
    detrainment: FloatFieldPlume,
    vapor: FloatField,
    saturation: FloatField,
    precipitation: FloatFieldPlume,
) -> None:
    """Integrate downdraft moisture and normalized rain evaporation.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        downdraft_origin: Input zero-based downdraft origin.
        flux: Input forced downdraft mass flux.
        energy: Input downdraft energy [J kg-1].
        saturation_energy: Input forced saturated energy [J kg-1].
        saturation_vapor: Input cloud-level saturation mixing ratio [kg kg-1].
        cloud_vapor: Input forced cloud-level environmental vapor [kg kg-1].
        environment_vapor: Input forced model-level vapor [kg kg-1].
        gamma: Input forced cloud-level thermodynamic gamma.
        entrainment: Input forced entrainment by plume.
        detrainment: Input forced detrainment by plume.
        vapor: Output downdraft vapor [kg kg-1].
        saturation: Output downdraft saturation vapor [kg kg-1].
        precipitation: Output normalized evaporation by plume.
    """
    from __externals__ import XLV

    with computation(PARALLEL), interval(...):
        vapor = 0.0
        saturation = 0.0
        precipitation[0, 0, 0][plume] = 0.0
    with computation(BACKWARD), interval(0, -1):
        if plume != constants.SHALLOW and error[0, 0][plume] == 0:
            if K == downdraft_origin[0, 0][plume]:
                dh = energy - saturation_energy
                saturation = saturation_vapor
                if dh < 0.0:
                    saturation = saturation + (1.0 / XLV) * (gamma / (1.0 + gamma)) * dh
                precipitation[0, 0, 0][plume] = flux * min(0.0, cloud_vapor - saturation)
                vapor = saturation
            elif K < downdraft_origin[0, 0][plume]:
                ent = entrainment[0, 0, 0][plume]
                det = detrainment[0, 0, 0][plume]
                denom = flux[0, 0, 1] - 0.5 * det + ent
                mixed = vapor[0, 0, 1]
                if denom != 0.0:
                    mixed = (vapor[0, 0, 1] * flux[0, 0, 1] - 0.5 * det * vapor[0, 0, 1] + ent * environment_vapor) / denom
                dh = energy - saturation_energy
                saturation = saturation_vapor + (1.0 / XLV) * (gamma / (1.0 + gamma)) * dh
                evaporation = mixed - saturation
                if evaporation > 0.0:
                    evaporation = 0.0
                    saturation = mixed
                precipitation[0, 0, 0][plume] = flux * evaporation
                vapor = saturation


def _integrate_downdraft_moisture(
    plume: Int,
    downdraft_origin: IntFieldIJPlume,
    height: FloatField,
    energy: FloatField,
    saturation_energy: FloatField,
    precipitation: FloatFieldPlume,
    available_precipitation: FloatFieldIJPlume,
    error: IntFieldIJPlume,
    total_evaporation: FloatFieldIJ,
    buoyancy: FloatFieldIJ,
    evaporation_scale: FloatFieldIJ,
) -> None:
    """Integrate moisture diagnostics, set errors, and calculate the evaporation cap.

    Args:
        plume: Plume index.
        downdraft_origin: Input zero-based downdraft origin.
        height: Input cloud-level height [m].
        energy: Input downdraft energy [J kg-1].
        saturation_energy: Input forced saturated energy [J kg-1].
        precipitation: Input normalized evaporation by plume.
        available_precipitation: Input updraft precipitation available for evaporation.
        error: Input/output column error codes by plume.
        total_evaporation: Output integrated normalized evaporation.
        buoyancy: Output height-integrated energy excess.
        evaporation_scale: Output evaporation cap multiplier.
    """
    with computation(FORWARD), interval(0, 1):
        total_evaporation = 0.0
        buoyancy = 0.0
        evaporation_scale = 1.0
        if plume != constants.SHALLOW and error[0, 0][plume] == 0:
            level = downdraft_origin[0, 0][plume]
            while level >= 0:
                total_evaporation += precipitation.at(K=level, ddim=[plume])
                buoyancy += (height.at(K=level + 1) - height.at(K=level)) * (energy.at(K=level) - saturation_energy.at(K=level))
                level -= 1
            if total_evaporation >= 0.0:
                error[0, 0][plume] = 70
            if buoyancy >= 0.0:
                error[0, 0][plume] = 73
            if abs(total_evaporation) > available_precipitation[0, 0][plume] and error[0, 0][plume] == 0:
                evaporation_scale = available_precipitation[0, 0][plume] / (1.0e-16 + abs(total_evaporation))


def _cap_downdraft_evaporation(
    plume: Int,
    downdraft_origin: IntFieldIJPlume,
    error: IntFieldIJPlume,
    scale: FloatFieldIJ,
    flux: FloatField,
    saturation: FloatField,
    precipitation: FloatFieldPlume,
    vapor: FloatField,
) -> None:
    """Apply the available-precipitation limit to the downdraft moisture profile.

    Args:
        plume: Plume index.
        downdraft_origin: Input zero-based downdraft origin.
        error: Input column error codes by plume.
        scale: Input evaporation multiplier.
        flux: Input forced downdraft mass flux.
        saturation: Input downdraft saturation vapor [kg kg-1].
        precipitation: Input/output normalized evaporation by plume.
        vapor: Input/output downdraft vapor [kg kg-1].
    """
    with computation(PARALLEL), interval(...):
        if plume != constants.SHALLOW and error[0, 0][plume] == 0 and scale != 1.0 and K <= downdraft_origin[0, 0][plume]:
            precipitation[0, 0, 0][plume] = precipitation[0, 0, 0][plume] * scale
            vapor = saturation + precipitation[0, 0, 0][plume] / (1.0e-16 + flux)


def _finish_downdraft_evaporation(
    plume: Int,
    downdraft_origin: IntFieldIJPlume,
    scale: FloatFieldIJ,
    precipitation: FloatFieldPlume,
    error: IntFieldIJPlume,
    total_evaporation: FloatFieldIJ,
) -> None:
    """Re-integrate capped evaporation in the same order as the reference.

    Args:
        plume: Plume index.
        downdraft_origin: Input zero-based downdraft origin.
        scale: Input evaporation multiplier.
        precipitation: Input capped evaporation by plume.
        error: Input/output column error codes by plume.
        total_evaporation: Input/output integrated normalized evaporation.
    """
    with computation(FORWARD), interval(0, 1):
        if plume != constants.SHALLOW and error[0, 0][plume] == 0 and scale != 1.0:
            total_evaporation = 0.0
            level = downdraft_origin[0, 0][plume]
            while level >= 0:
                total_evaporation += precipitation.at(K=level, ddim=[plume])
                level -= 1
            if total_evaporation >= 0.0:
                error[0, 0][plume] = 70


class DowndraftPlumeModel(NDSLRuntime):
    """Run section 5: downdraft origin, mass exchange and moisture."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        scheme_config: GF2020CumulusParameterizationConfig,
    ) -> None:
        """Construct downdraft stencils and scratch.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate scratch.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)

        # initialize locals
        self._locals = DowndraftLocals.make_locals(quantity_factory)

        # construct stencils
        self._origin = stencil_factory.from_dims_halo(
            func=_downdraft_origin,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._pdf_parameters = stencil_factory.from_dims_halo(
            func=_downdraft_pdf_parameters,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "CUM_HEI_DOWN_LAND_DP": Float(scheme_config.physics.CUM_HEI_DOWN_LAND[0]),
                "CUM_HEI_DOWN_LAND_MD": Float(scheme_config.physics.CUM_HEI_DOWN_LAND[2]),
                "CUM_HEI_DOWN_LAND_SH": Float(scheme_config.physics.CUM_HEI_DOWN_LAND[1]),
                "CUM_HEI_DOWN_OCEAN_DP": Float(scheme_config.physics.CUM_HEI_DOWN_OCEAN[0]),
                "CUM_HEI_DOWN_OCEAN_MD": Float(scheme_config.physics.CUM_HEI_DOWN_OCEAN[2]),
                "CUM_HEI_DOWN_OCEAN_SH": Float(scheme_config.physics.CUM_HEI_DOWN_OCEAN[1]),
            },
        )

        self._pdf = stencil_factory.from_dims_halo(
            func=_downdraft_pdf,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._peak = stencil_factory.from_dims_halo(
            func=mass_flux_peak,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._smooth = stencil_factory.from_dims_halo(
            func=_smooth_downdraft_pdf,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._normalize = stencil_factory.from_dims_halo(
            func=_normalize_downdraft_pdf,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._lateral_exchange = stencil_factory.from_dims_halo(
            func=_downdraft_lateral_exchange,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._energy_and_momentum = stencil_factory.from_dims_halo(
            func=_downdraft_energy_and_momentum,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"PGCON": scheme_config.internal.PGCON},
        )

        self._check_buoyancy = stencil_factory.from_dims_halo(
            func=_check_downdraft_buoyancy,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._moisture = stencil_factory.from_dims_halo(
            func=_downdraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"XLV": constants.XLV},
        )

        self._integrate_moisture = stencil_factory.from_dims_halo(
            func=_integrate_downdraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._cap_evaporation = stencil_factory.from_dims_halo(
            func=_cap_downdraft_evaporation,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._finish_evaporation = stencil_factory.from_dims_halo(
            func=_finish_downdraft_evaporation,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

    def __call__(
        self,
        plume: Int,
        error: Local,
        updraft_origin: Local,
        cloud_base: Local,
        cloud_top: Local,
        detrainment_level: Local,
        max_height: Local,
        min_depth: Local,
        topography: Local,
        height: Local,
        saturation_energy: Local,
        height_limit: Local,
        downdraft_origin: Local,
        surface_pressure: Local,
        ocean_fraction: Local,
        pressure: Local,
        momentum_factor: Local,
        rate: Local,
        detrainment_rate: Local,
        stored_flux: Local,
        current_flux: Local,
        modified_flux: Local,
        forced_entrainment: Local,
        forced_detrainment: Local,
        entrainment: Local,
        detrainment: Local,
        momentum_entrainment: Local,
        momentum_detrainment: Local,
        environment_energy: Local,
        cloud_u: Local,
        cloud_v: Local,
        environment_u: Local,
        environment_v: Local,
        energy: Local,
        u: Local,
        v: Local,
        energy_excess: Local,
        energy_integral: Local,
        saturation_vapor: Local,
        cloud_vapor: Local,
        environment_vapor: Local,
        gamma: Local,
        vapor: Local,
        saturation: Local,
        precipitation: Local,
        available_precipitation: Local,
        total_evaporation: Local,
        moisture_buoyancy: Local,
    ) -> None:
        """Run the supported no-wet-bulb, single-moment downdraft path.

        All profiles are bottom-to-top. Plume-indexed fields have the plume
        dimension last; levels are zero-based, with -1 for no shallow origin.

        Args:
            plume: Plume index.
            error: Input/output column error codes by plume.
            updraft_origin: Input source level by plume.
            cloud_base: Input cloud-base level by plume.
            cloud_top: Input cloud-top level by plume.
            detrainment_level: Input/output detrainment level.
            max_height: Input maximum downdraft origin height [m].
            min_depth: Input minimum cloud depth [m].
            topography: Input surface elevation [m].
            height: Input cloud-level height [m].
            saturation_energy: Input forced saturated energy [J kg-1].
            height_limit: Output upper origin-search level.
            downdraft_origin: Output downdraft origin by plume.
            surface_pressure: Input surface pressure [hPa].
            ocean_fraction: Input ocean fraction.
            pressure: Input cloud-level pressure [hPa].
            momentum_factor: Input momentum mixing coefficient.
            rate: Input/output downdraft entrainment rate [m-1].
            detrainment_rate: Output downdraft detrainment rate [m-1].
            stored_flux: Input/output forced mass flux by plume.
            current_flux: Output current downdraft mass flux.
            modified_flux: Input/output modified downdraft mass flux.
            forced_entrainment: Output forced mass entrainment by plume.
            forced_detrainment: Output forced mass detrainment by plume.
            entrainment: Output current mass entrainment.
            detrainment: Output current mass detrainment.
            momentum_entrainment: Output momentum entrainment.
            momentum_detrainment: Output momentum detrainment.
            environment_energy: Input model-level energy [J kg-1].
            cloud_u: Input cloud-level zonal wind [m s-1].
            cloud_v: Input cloud-level meridional wind [m s-1].
            environment_u: Input model-level zonal wind [m s-1].
            environment_v: Input model-level meridional wind [m s-1].
            energy: Output downdraft energy [J kg-1].
            u: Output downdraft zonal wind [m s-1].
            v: Output downdraft meridional wind [m s-1].
            energy_excess: Output downdraft energy excess [J kg-1].
            energy_integral: Output height-integrated downdraft energy excess.
            saturation_vapor: Input cloud-level saturation mixing ratio [kg kg-1].
            cloud_vapor: Input forced cloud-level vapor [kg kg-1].
            environment_vapor: Input model-level vapor [kg kg-1].
            gamma: Input cloud-level thermodynamic gamma.
            vapor: Output downdraft vapor [kg kg-1].
            saturation: Output downdraft saturation vapor [kg kg-1].
            precipitation: Output normalized evaporation by plume.
            available_precipitation: Input updraft precipitation available for evaporation.
            total_evaporation: Output integrated normalized evaporation.
            moisture_buoyancy: Output height-integrated energy excess.
        """
        # 5.1 Determine downdraft origin limits.
        self._origin(
            plume,
            error,
            updraft_origin,
            cloud_base,
            cloud_top,
            detrainment_level,
            max_height,
            min_depth,
            topography,
            height,
            saturation_energy,
            height_limit,
            downdraft_origin,
        )

        # 5.2 Downdraft mass flux and lateral exchange profiles.
        self._pdf_parameters(
            plume,
            error,
            downdraft_origin,
            surface_pressure,
            ocean_fraction,
            pressure,
            self._locals.alpha,
            self._locals.beta,
            self._locals.valid,
        )
        self._pdf(plume, error, downdraft_origin, self._locals.alpha, self._locals.beta, stored_flux, self._locals.flux)
        self._peak(self._locals.flux, self._locals.peak, self._locals.maximum)
        self._smooth(plume, self._locals.valid, self._locals.peak, self._locals.flux, self._locals.smooth)
        self._peak(self._locals.flux, self._locals.peak, self._locals.maximum)
        self._normalize(plume, self._locals.valid, downdraft_origin, self._locals.maximum, error, self._locals.flux, stored_flux)
        self._lateral_exchange(
            plume,
            error,
            downdraft_origin,
            self._locals.peak,
            momentum_factor,
            height,
            self._locals.flux,
            rate,
            detrainment_rate,
            current_flux,
            modified_flux,
            forced_entrainment,
            forced_detrainment,
            entrainment,
            detrainment,
            momentum_entrainment,
            momentum_detrainment,
        )

        # 5.3 Downdraft thermodynamic and moisture budget.
        self._energy_and_momentum(
            plume,
            error,
            downdraft_origin,
            height,
            saturation_energy,
            environment_energy,
            cloud_u,
            cloud_v,
            environment_u,
            environment_v,
            self._locals.flux,
            forced_entrainment,
            forced_detrainment,
            momentum_entrainment,
            momentum_detrainment,
            energy,
            u,
            v,
            energy_excess,
        )
        self._check_buoyancy(plume, downdraft_origin, height, energy_excess, error, energy_integral)
        self._moisture(
            plume,
            error,
            downdraft_origin,
            self._locals.flux,
            energy,
            saturation_energy,
            saturation_vapor,
            cloud_vapor,
            environment_vapor,
            gamma,
            forced_entrainment,
            forced_detrainment,
            vapor,
            saturation,
            precipitation,
        )
        self._integrate_moisture(
            plume,
            downdraft_origin,
            height,
            energy,
            saturation_energy,
            precipitation,
            available_precipitation,
            error,
            total_evaporation,
            moisture_buoyancy,
            self._locals.evaporation_scale,
        )
        self._cap_evaporation(plume, downdraft_origin, error, self._locals.evaporation_scale, self._locals.flux, saturation, precipitation, vapor)
        self._finish_evaporation(plume, downdraft_origin, self._locals.evaporation_scale, precipitation, error, total_evaporation)
