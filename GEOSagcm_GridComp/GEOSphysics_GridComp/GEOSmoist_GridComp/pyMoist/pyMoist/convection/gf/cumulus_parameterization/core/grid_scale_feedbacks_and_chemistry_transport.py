import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, Quantity, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import BACKWARD, FORWARD, PARALLEL, K, computation, exp, interval, sqrt
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.scheme_parameters_and_initialization import FloatFieldIJEnsemble
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, FloatFieldPlume, IntFieldIJPlume
from pyMoist.convection_tracers import (
    CONVECTION_TRACER_DIM,
    ConvectionTracerMetaDataTable_Float,
    ConvectionTracerMetaDataTable_x4,
    FloatField_ConvectionTracers,
    FloatFieldIJ_ConvectionTracers,
)


def _tracer_cloud_levels(
    plume: Int,
    error: IntFieldIJPlume,
    chemistry: FloatField_ConvectionTracers,
    cloud_chemistry: FloatField_ConvectionTracers,
) -> None:
    """Copy environmental tracers to the cloud levels used by GF2020.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        chemistry: Input bottom-to-top environmental tracer mixing ratios.
        cloud_chemistry: Output cloud-level tracer mixing ratios through ktf.
    """
    from __externals__ import NUMBER_OF_TRACERS

    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0:
            species = 0
            while species < NUMBER_OF_TRACERS:
                cloud_chemistry[0, 0, 0][species] = chemistry[0, 0, 0][species]
                species += 1


def _tracer_cloud_boundary(
    plume: Int,
    error: IntFieldIJPlume,
    source_level: IntFieldIJPlume,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    cloud_chemistry: FloatField_ConvectionTracers,
    boundary: FloatFieldIJ_ConvectionTracers,
) -> None:
    """Average each tracer over the Fortran source-parcel layer.

    Args:
        plume: Plume index.
        layer_depth: Plume-specific source-layer pressure depth [hPa].
        error: Input column error codes by plume.
        source_level: Input zero-based updraft origin by plume.
        ocean_fraction: Input ocean fraction.
        pressure: Input model-level pressure [hPa], bottom to top.
        cloud_chemistry: Input cloud-level tracer mixing ratios.
        boundary: Output source-parcel mixing ratio for each tracer.
    """
    from __externals__ import AVE_LAYER_DP, AVE_LAYER_MD, AVE_LAYER_SH, BC_METH, NUMBER_OF_TRACERS, k_end

    with computation(FORWARD), interval(0, 1):
        if plume == constants.DEEP:
            layer_depth = AVE_LAYER_DP
        elif plume == constants.MID:
            layer_depth = AVE_LAYER_MD
        elif plume == constants.SHALLOW:
            layer_depth = AVE_LAYER_SH

        if error[0, 0][plume] == 0:
            source = source_level[0, 0][plume]
            species = 0
            while species < NUMBER_OF_TRACERS:
                average = 0.0
                if BC_METH == 0:
                    count = min(source + 1, 3)
                    level = 0
                    while level < count:
                        average = average + cloud_chemistry.at(K=source - level, ddim=[species])
                        level += 1
                    average = average / count
                else:
                    depth = layer_depth * ((1.0 - ocean_fraction) + ocean_fraction * 0.3)
                    source_pressure = pressure.at(K=source)
                    begin_target = source_pressure + 0.5 * depth
                    end_target = source_pressure - 0.5 * depth
                    begin = 0
                    end = 0
                    level = 1
                    while level <= k_end - 1:
                        if abs(pressure.at(K=level) - begin_target) < abs(pressure.at(K=begin) - begin_target):
                            begin = level
                        if abs(pressure.at(K=level) - end_target) < abs(pressure.at(K=end) - end_target):
                            end = level
                        level += 1
                    if begin >= end:
                        average = cloud_chemistry.at(K=source, ddim=[species])
                    else:
                        total_pressure = 1.0e-6
                        level = begin
                        searching = True
                        while level <= k_end - 1 and searching:
                            dp = -(pressure.at(K=level + 1) - pressure.at(K=level))
                            if total_pressure + dp <= depth:
                                total_pressure = total_pressure + dp
                                average = average + cloud_chemistry.at(K=level, ddim=[species]) * dp
                                level += 1
                            else:
                                dp = depth - total_pressure
                                total_pressure = total_pressure + dp
                                average = average + cloud_chemistry.at(K=level, ddim=[species]) * dp
                                searching = False
                        average = average / total_pressure
                boundary[0, 0][species] = average
                species += 1


def _tracer_updraft(
    plume: Int,
    error: IntFieldIJPlume,
    source_level: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    cloud_height: FloatField,
    cloud_pressure: FloatField,
    cloud_temperature: FloatField,
    cloud_condensate: FloatFieldPlume,
    deep_velocity: FloatField,
    mid_velocity: FloatField,
    base_mass_flux: FloatFieldIJPlume,
    updraft_mass_flux: FloatField,
    updraft_entrainment: FloatField,
    updraft_detrainment: FloatField,
    chemistry: FloatField_ConvectionTracers,
    cloud_chemistry: FloatField_ConvectionTracers,
    boundary: FloatFieldIJ_ConvectionTracers,
    scavenging_fraction: ConvectionTracerMetaDataTable_Float,
    henry_constants: ConvectionTracerMetaDataTable_x4,
    updraft: FloatField_ConvectionTracers,
    scavenged: FloatField_ConvectionTracers,
    total_scavenged: FloatFieldIJ_ConvectionTracers,
) -> None:
    """Transport and scavenge non-GEOS-Chem tracers in an updraft.

    Args:
        plume: Deep or congestus plume index.
        error: Input column error codes by plume.
        source_level: Input zero-based updraft origin by plume.
        cloud_top: Input zero-based cloud top by plume.
        cloud_height: Input cloud-level height [m].
        cloud_pressure: Input cloud-level pressure [hPa].
        cloud_temperature: Input updraft temperature [K].
        cloud_condensate: Input updraft condensate mixing ratio by plume.
        deep_velocity: Input deep-plume updraft speed [m s-1].
        mid_velocity: Input congestus updraft speed [m s-1].
        base_mass_flux: Input cloud-base mass flux by plume.
        updraft_mass_flux: Input normalized forced updraft mass-flux profile.
        updraft_entrainment: Input normalized forced entrainment profile.
        updraft_detrainment: Input normalized forced detrainment profile.
        chemistry: Input environmental tracer mixing ratios.
        cloud_chemistry: Input cloud-level tracer mixing ratios.
        boundary: Input tracer source-parcel mixing ratios.
        scavenging_fraction: Input aerosol scavenging efficiencies.
        henry_constants: Input Henry-law coefficients for each species.
        updraft: Output updraft tracer mixing ratios.
        scavenged: Output tracer concentrations scavenged by rain.
        total_scavenged: Output column-integrated scavenged tracer.
    """
    from __externals__ import NUMBER_OF_TRACERS, USE_TRACER_SCAVEN

    with computation(FORWARD), interval(0, 1):
        species = 0
        while species < NUMBER_OF_TRACERS:
            total_scavenged[0, 0][species] = 0.0
            species += 1
    with computation(PARALLEL), interval(...):
        species = 0
        while species < NUMBER_OF_TRACERS:
            updraft[0, 0, 0][species] = cloud_chemistry[0, 0, 0][species]
            scavenged[0, 0, 0][species] = 0.0
            if error[0, 0][plume] == 0 and K <= source_level[0, 0][plume]:
                updraft[0, 0, 0][species] = boundary[0, 0][species]
            species += 1
    with computation(FORWARD), interval(1, -1):
        if error[0, 0][plume] == 0 and K > source_level[0, 0][plume] and K <= cloud_top[0, 0][plume] + 1:
            mass = base_mass_flux[0, 0][plume]
            flux = mass * updraft_mass_flux[0, 0, -1]
            entrainment = mass * updraft_entrainment[0, 0, -1]
            detrainment = 0.5 * (mass * updraft_detrainment[0, 0, -1])
            denominator = flux - detrainment + entrainment
            velocity = deep_velocity
            if plume == constants.MID:
                velocity = mid_velocity
            dz = cloud_height - cloud_height[0, 0, -1]
            dp = 100.0 * (cloud_pressure - cloud_pressure[0, 0, 1])
            species = 0
            while species < NUMBER_OF_TRACERS:
                previous = updraft[0, 0, -1][species]
                if denominator > 0.0:
                    value = (previous * flux - previous * detrainment + chemistry[0, 0, -1][species] * entrainment) / denominator
                else:
                    value = previous
                removed = 0.0
                if USE_TRACER_SCAVEN == 1:
                    fraction = scavenging_fraction.A[species]
                    if fraction > 1.0e-6:
                        removed = max(0.0, value * (1.0 - exp(-fraction * (dz / 1000.0))))
                    elif henry_constants.A[species, 0] > 1.0e-6:
                        correction = 1.0 / cloud_temperature - 1.0 / 298.15
                        henry = (
                            henry_constants.A[species, 0]
                            * exp(henry_constants.A[species, 1] * correction)
                            * (8.205e-2 * cloud_temperature)
                            * (1.0 + henry_constants.A[species, 2] * exp(henry_constants.A[species, 3] * correction) / 1.175e-4)
                        )
                        liquid = henry * cloud_condensate[0, 0, 0][plume]
                        liquid = liquid / (1.0 + liquid)
                        removed = max(0.0, value * (1.0 - exp(-liquid * 2.0e-3 * dz / max(velocity, 0.1))))
                scavenged[0, 0, 0][species] = removed
                updraft[0, 0, 0][species] = value - removed
                total_scavenged[0, 0][species] = total_scavenged[0, 0][species] + removed * dp / MAPL_GRAV
                species += 1


def _tracer_downdraft(
    plume: Int,
    error: IntFieldIJPlume,
    downdraft_start: IntFieldIJPlume,
    cloud_pressure: FloatField,
    base_mass_flux: FloatFieldIJPlume,
    downdraft_mass_flux: FloatFieldPlume,
    downdraft_entrainment: FloatFieldPlume,
    downdraft_detrainment: FloatFieldPlume,
    downdraft_rain: FloatFieldPlume,
    integrated_rain: FloatFieldIJPlume,
    integrated_evaporation: FloatFieldIJ,
    chemistry: FloatField_ConvectionTracers,
    cloud_chemistry: FloatField_ConvectionTracers,
    total_scavenged: FloatFieldIJ_ConvectionTracers,
    downdraft: FloatField_ConvectionTracers,
    evaporated: FloatField_ConvectionTracers,
) -> None:
    """Transport tracers and evaporated rain in a downdraft.

    Args:
        plume: Deep or congestus plume index.
        error: Input column error codes by plume.
        downdraft_start: Input zero-based downdraft origin by plume.
        cloud_pressure: Input cloud-level pressure [hPa].
        base_mass_flux: Input cloud-base mass flux by plume.
        downdraft_mass_flux: Input normalized forced downdraft mass flux by plume.
        downdraft_entrainment: Input normalized forced entrainment by plume.
        downdraft_detrainment: Input normalized forced detrainment by plume.
        downdraft_rain: Input normalized downdraft evaporation by plume.
        integrated_rain: Input normalized column precipitation by plume.
        integrated_evaporation: Input normalized column downdraft evaporation.
        chemistry: Input environmental tracer mixing ratios.
        cloud_chemistry: Input cloud-level tracer mixing ratios.
        total_scavenged: Input column-integrated scavenged tracer.
        downdraft: Output downdraft tracer mixing ratios.
        evaporated: Output negative tracer evaporation terms.
    """
    from __externals__ import NUMBER_OF_TRACERS, USE_TRACER_EVAP

    with computation(PARALLEL), interval(...):
        species = 0
        while species < NUMBER_OF_TRACERS:
            downdraft[0, 0, 0][species] = 0.0
            evaporated[0, 0, 0][species] = 0.0
            species += 1
    with computation(BACKWARD), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= downdraft_start[0, 0][plume]:
            mass = base_mass_flux[0, 0][plume]
            fraction_evaporated = -(mass * integrated_evaporation) / (1.0e-16 + mass * integrated_rain[0, 0][plume])
            fraction = 0.0
            if USE_TRACER_EVAP == 1:
                fraction = (mass * downdraft_rain[0, 0, 0][plume]) / (1.0e-16 + mass * integrated_evaporation) * fraction_evaporated
                if K != downdraft_start[0, 0][plume]:
                    fraction = min(1.0, max(fraction, 0.0))
            dp = 100.0 * (cloud_pressure - cloud_pressure[0, 0, 1])
            flux = mass * downdraft_mass_flux[0, 0, 1][plume]
            entrainment = mass * downdraft_entrainment[0, 0, 0][plume]
            detrainment = 0.5 * (mass * downdraft_detrainment[0, 0, 0][plume])
            denominator = flux - detrainment + entrainment
            species = 0
            while species < NUMBER_OF_TRACERS:
                if K == downdraft_start[0, 0][plume]:
                    value = cloud_chemistry[0, 0, 0][species]
                elif denominator > 0.0:
                    previous = downdraft[0, 0, 1][species]
                    value = (previous * flux - previous * detrainment + chemistry[0, 0, 0][species] * entrainment) / denominator
                else:
                    value = downdraft[0, 0, 1][species]
                added = -fraction * total_scavenged[0, 0][species] * MAPL_GRAV / dp
                evaporated[0, 0, 0][species] = added
                downdraft[0, 0, 0][species] = value - added
                species += 1


def _tracer_implicit_coefficients(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    cloud_pressure: FloatField,
    base_mass_flux: FloatFieldIJPlume,
    efficiency: FloatFieldIJPlume,
    environment_flux: FloatField,
    updraft_mass_flux: FloatField,
    downdraft_mass_flux: FloatFieldPlume,
    chemistry: FloatField_ConvectionTracers,
    updraft: FloatField_ConvectionTracers,
    downdraft: FloatField_ConvectionTracers,
    scavenged: FloatField_ConvectionTracers,
    evaporated: FloatField_ConvectionTracers,
    lower: FloatField,
    diagonal: FloatField,
    upper: FloatField,
    rhs: FloatField_ConvectionTracers,
) -> None:
    """Build the implicit tracer transport system and its right-hand sides.

    Args:
        plume: Deep or congestus plume index.
        error: Input column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        cloud_pressure: Input cloud-level pressure [hPa].
        base_mass_flux: Input cloud-base mass flux by plume.
        efficiency: Input downdraft efficiency by plume.
        environment_flux: Input normalized environmental mass flux.
        updraft_mass_flux: Input normalized forced updraft mass flux.
        downdraft_mass_flux: Input normalized forced downdraft mass flux by plume.
        chemistry: Input environmental tracer mixing ratios.
        updraft: Input updraft tracer mixing ratios.
        downdraft: Input downdraft tracer mixing ratios.
        scavenged: Input tracer concentrations scavenged by rain.
        evaporated: Input negative tracer evaporation terms.
        lower: Output lower diagonal of the transport matrix.
        diagonal: Output main diagonal of the transport matrix.
        upper: Output upper diagonal of the transport matrix.
        rhs: Output tracer-specific right-hand sides.
    """
    from __externals__ import ALP1, DTIME, NUMBER_OF_TRACERS, USE_TRACER_EVAP, USE_TRACER_SCAVEN

    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            mass = base_mass_flux[0, 0][plume]
            edt = efficiency[0, 0][plume]
            env = mass * environment_flux
            env_next = mass * environment_flux[0, 0, 1]
            fp = 0.5 * (env + abs(env))
            fm = 0.5 * (env - abs(env))
            fp_next = 0.5 * (env_next + abs(env_next))
            fm_next = 0.5 * (env_next - abs(env_next))
            beta = DTIME * MAPL_GRAV / (100.0 * (cloud_pressure - cloud_pressure[0, 0, 1]))
            lower = ALP1 * beta * fm
            diagonal = 1.0 + ALP1 * beta * (fp - fm_next)
            upper = -ALP1 * beta * fp_next
            flux_up = mass * updraft_mass_flux
            flux_up_next = mass * updraft_mass_flux[0, 0, 1]
            flux_down = mass * downdraft_mass_flux[0, 0, 0][plume]
            flux_down_next = mass * downdraft_mass_flux[0, 0, 1][plume]
            species = 0
            while species < NUMBER_OF_TRACERS:
                value = (
                    chemistry[0, 0, 0][species]
                    - (flux_up_next * updraft[0, 0, 1][species] - flux_up * updraft[0, 0, 0][species]) * beta
                    + (flux_down_next * downdraft[0, 0, 1][species] - flux_down * downdraft[0, 0, 0][species]) * beta * edt
                )
                if USE_TRACER_EVAP == 1:
                    value = value - 0.5 * edt * (flux_down * evaporated[0, 0, 0][species] + flux_down_next * evaporated[0, 0, 1][species]) * beta
                if USE_TRACER_SCAVEN > 0:
                    value = value - 0.5 * (flux_up * scavenged[0, 0, 0][species] + flux_up_next * scavenged[0, 0, 1][species]) * beta
                value = value + (1.0 - ALP1) * beta * (
                    -fm * chemistry.at(K=max(0, K - 1), ddim=[species]) + (fm_next - fp) * chemistry[0, 0, 0][species] + fp_next * chemistry[0, 0, 1][species]
                )
                rhs[0, 0, 0][species] = value
                species += 1


def _tracer_implicit_solve(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    lower: FloatField,
    diagonal: FloatField,
    upper: FloatField,
    factor: FloatField,
    rhs: FloatField_ConvectionTracers,
    chemistry: FloatField_ConvectionTracers,
    tendency: FloatField_ConvectionTracers,
) -> None:
    """Solve the shared tridiagonal matrix for each tracer species.

    Args:
        plume: Deep or congestus plume index.
        error: Input column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        lower: Input lower diagonal.
        diagonal: Input main diagonal.
        upper: Input upper diagonal.
        factor: Output forward-elimination factor.
        rhs: Input/output tracer right-hand sides and solutions.
        chemistry: Input environmental tracer mixing ratios.
        tendency: Output implicit transport tendencies.
    """
    from __externals__ import DTIME, NUMBER_OF_TRACERS

    with computation(FORWARD), interval(0, 1):
        if error[0, 0][plume] == 0:
            factor = 0.0
            if cloud_top[0, 0][plume] > 0:
                factor = -upper / diagonal
            species = 0
            while species < NUMBER_OF_TRACERS:
                rhs[0, 0, 0][species] = rhs[0, 0, 0][species] / diagonal
                species += 1
    with computation(FORWARD), interval(1, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            inverse = 1.0 / (diagonal + lower * factor[0, 0, -1])
            factor = 0.0
            if K < cloud_top[0, 0][plume]:
                factor = -upper * inverse
            species = 0
            while species < NUMBER_OF_TRACERS:
                rhs[0, 0, 0][species] = inverse * (rhs[0, 0, 0][species] - lower * rhs[0, 0, -1][species])
                species += 1
    with computation(BACKWARD), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            species = 0
            while species < NUMBER_OF_TRACERS:
                if K < cloud_top[0, 0][plume]:
                    rhs[0, 0, 0][species] = rhs[0, 0, 0][species] + factor * rhs[0, 0, 1][species]
                tendency[0, 0, 0][species] = (rhs[0, 0, 0][species] - chemistry[0, 0, 0][species]) / DTIME
                species += 1


def _tracer_residual(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    cloud_pressure: FloatField,
    base_mass_flux: FloatFieldIJPlume,
    efficiency: FloatFieldIJPlume,
    updraft_mass_flux: FloatField,
    downdraft_mass_flux: FloatFieldPlume,
    scavenged: FloatField_ConvectionTracers,
    evaporated: FloatField_ConvectionTracers,
    residual: FloatFieldIJ_ConvectionTracers,
    tendency: FloatField_ConvectionTracers,
) -> None:
    """Apply the reference column residual correction to tracer tendencies.

    Args:
        plume: Deep or congestus plume index.
        error: Input column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        cloud_pressure: Input cloud-level pressure [hPa].
        base_mass_flux: Input cloud-base mass flux by plume.
        efficiency: Input downdraft efficiency by plume.
        updraft_mass_flux: Input normalized forced updraft mass flux.
        downdraft_mass_flux: Input normalized forced downdraft mass flux by plume.
        scavenged: Input tracer concentrations scavenged by rain.
        evaporated: Input negative tracer evaporation terms.
        residual: Output column-integrated scavenging minus evaporation.
        tendency: Input/output tracer transport tendencies.
    """
    from __externals__ import NUMBER_OF_TRACERS

    with computation(FORWARD), interval(0, 1):
        species = 0
        while species < NUMBER_OF_TRACERS:
            residual[0, 0][species] = 0.0
            species += 1
    with computation(FORWARD), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            mass = base_mass_flux[0, 0][plume]
            edt = efficiency[0, 0][plume]
            dp = 100.0 * (cloud_pressure - cloud_pressure[0, 0, 1])
            species = 0
            while species < NUMBER_OF_TRACERS:
                evap = (
                    -0.5
                    * (
                        mass * downdraft_mass_flux[0, 0, 0][plume] * evaporated[0, 0, 0][species]
                        + mass * downdraft_mass_flux[0, 0, 1][plume] * evaporated[0, 0, 1][species]
                    )
                    * MAPL_GRAV
                    / dp
                    * edt
                )
                wetdep = 0.5 * (mass * updraft_mass_flux * scavenged[0, 0, 0][species] + mass * updraft_mass_flux[0, 0, 1] * scavenged[0, 0, 1][species]) * MAPL_GRAV / dp
                residual[0, 0][species] = residual[0, 0][species] + (wetdep - evap) * dp / MAPL_GRAV
                species += 1
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            beta = MAPL_GRAV / (cloud_pressure.at(K=0) - cloud_pressure.at(K=cloud_top[0, 0][plume] + 1))
            species = 0
            while species < NUMBER_OF_TRACERS:
                if residual[0, 0][species] < 0.0:
                    tendency[0, 0, 0][species] = tendency[0, 0, 0][species] + residual[0, 0][species] * beta
                species += 1


def _restore_tracer_transport_fluxes(
    plume: Int,
    error: IntFieldIJPlume,
    base_mass_flux: FloatFieldIJPlume,
    integrated_rain: FloatFieldIJPlume,
    updraft_mass_flux: FloatFieldPlume,
    downdraft_mass_flux: FloatFieldPlume,
    updraft_entrainment: FloatFieldPlume,
    updraft_detrainment: FloatFieldPlume,
    downdraft_entrainment: FloatFieldPlume,
    downdraft_detrainment: FloatFieldPlume,
    updraft_rain: FloatFieldPlume,
    downdraft_rain: FloatFieldPlume,
) -> None:
    """Reproduce the Fortran tracer section's scale-and-restore roundoff.

    Args:
        plume: Deep or congestus plume index.
        error: Input column error codes by plume.
        base_mass_flux: Input cloud-base mass flux by plume.
        integrated_rain: Input/output normalized integrated rain by plume.
        updraft_mass_flux: Input/output normalized updraft mass flux by plume.
        downdraft_mass_flux: Input/output normalized downdraft mass flux by plume.
        updraft_entrainment: Input/output normalized updraft entrainment by plume.
        updraft_detrainment: Input/output normalized updraft detrainment by plume.
        downdraft_entrainment: Input/output normalized downdraft entrainment by plume.
        downdraft_detrainment: Input/output normalized downdraft detrainment by plume.
        updraft_rain: Input/output normalized updraft precipitation by plume.
        downdraft_rain: Input/output normalized downdraft evaporation by plume.
    """
    with computation(FORWARD), interval(0, 1):
        if error[0, 0][plume] == 0:
            mass = base_mass_flux[0, 0][plume]
            value = mass * integrated_rain[0, 0][plume]
            integrated_rain[0, 0][plume] = value / (mass + 1.0e-16)
    with computation(PARALLEL), interval(...):
        if error[0, 0][plume] == 0:
            mass = base_mass_flux[0, 0][plume]
            denominator = mass + 1.0e-16
            value = mass * updraft_mass_flux[0, 0, 0][plume]
            updraft_mass_flux[0, 0, 0][plume] = value / denominator
            value = mass * downdraft_mass_flux[0, 0, 0][plume]
            downdraft_mass_flux[0, 0, 0][plume] = value / denominator
            value = mass * updraft_entrainment[0, 0, 0][plume]
            updraft_entrainment[0, 0, 0][plume] = value / denominator
            value = mass * updraft_detrainment[0, 0, 0][plume]
            updraft_detrainment[0, 0, 0][plume] = value / denominator
            value = mass * downdraft_entrainment[0, 0, 0][plume]
            downdraft_entrainment[0, 0, 0][plume] = value / denominator
            value = mass * downdraft_detrainment[0, 0, 0][plume]
            downdraft_detrainment[0, 0, 0][plume] = value / denominator
            value = mass * updraft_rain[0, 0, 0][plume]
            updraft_rain[0, 0, 0][plume] = value / denominator
            value = mass * downdraft_rain[0, 0, 0][plume]
            downdraft_rain[0, 0, 0][plume] = value / denominator


@dataclasses.dataclass
class GridScaleFeedbackLocals(LocalState):
    """Column-integrated kinetic energy and momentum change."""

    dissipated_energy: Local = dataclasses.field(metadata={"name": "dissipated_energy", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float})
    momentum_change: Local = dataclasses.field(metadata={"name": "momentum_change", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float})


@dataclasses.dataclass
class ChemistryTransportLocals(LocalState):
    """Scratch for one plume's tracer transport."""

    cloud: Local = dataclasses.field(metadata={"name": "cloud", "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    updraft: Local = dataclasses.field(metadata={"name": "updraft", "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    downdraft: Local = dataclasses.field(metadata={"name": "downdraft", "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    scavenged: Local = dataclasses.field(metadata={"name": "scavenged", "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    evaporated: Local = dataclasses.field(metadata={"name": "evaporated", "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    rhs: Local = dataclasses.field(metadata={"name": "rhs", "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    boundary: Local = dataclasses.field(metadata={"name": "boundary", "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    total_scavenged: Local = dataclasses.field(metadata={"name": "total_scavenged", "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    residual: Local = dataclasses.field(metadata={"name": "residual", "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "units": "1", "dtype": Float})
    lower: Local = dataclasses.field(metadata={"name": "lower", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    diagonal: Local = dataclasses.field(metadata={"name": "diagonal", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    upper: Local = dataclasses.field(metadata={"name": "upper", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    factor: Local = dataclasses.field(metadata={"name": "factor", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})


class ChemistryTransport(NDSLRuntime):
    """CNV tracer transport without GEOS-Chem washout for one plume."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        use_gcc_washout: Quantity,
    ) -> None:
        """Allocate tracer scratch and compile the transport stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate scratch.
            config: GF interface and shared-physics settings.
            use_gcc_washout: Per-species flags from the populated tracer state.

        Raises:
            ValueError: Tracer metadata has the wrong length.
            NotImplementedError: A tracer requests GEOS-Chem washout.
        """
        super().__init__(stencil_factory)
        number_of_tracers = int(config.NUMBER_OF_TRACERS)
        flags = use_gcc_washout.field
        if flags.shape != (number_of_tracers,):
            raise ValueError("use_gcc_washout must contain one value per convection tracer")
        if bool(flags.any()):
            raise NotImplementedError("GF2020 GEOS-Chem tracer washout is not implemented")
        self._config = config
        self._locals = ChemistryTransportLocals.make_locals(quantity_factory, data_dimensions={CONVECTION_TRACER_DIM: number_of_tracers})
        ntr = {"NUMBER_OF_TRACERS": number_of_tracers}
        self._tracer_cloud_levels = stencil_factory.from_dims_halo(
            func=_tracer_cloud_levels,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"NUMBER_OF_TRACERS": number_of_tracers},
        )
        self._tracer_cloud_boundary = stencil_factory.from_dims_halo(
            func=_tracer_cloud_boundary,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "NUMBER_OF_TRACERS": number_of_tracers,
                "BC_METH": config.BC_METH,
                "AVE_LAYER_DP": config.AVE_LAYER_DP,
                "AVE_LAYER_MD": config.AVE_LAYER_MD,
                "AVE_LAYER_SH": config.AVE_LAYER_SH,
            },
        )
        self._tracer_updraft = stencil_factory.from_dims_halo(
            func=_tracer_updraft,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"NUMBER_OF_TRACERS": number_of_tracers, "USE_TRACER_SCAVEN": config.USE_TRACER_SCAVEN},
        )
        self._tracer_downdraft = stencil_factory.from_dims_halo(
            func=_tracer_downdraft,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"NUMBER_OF_TRACERS": number_of_tracers, "USE_TRACER_EVAP": config.USE_TRACER_EVAP},
        )
        self._tracer_implicit_coefficients = stencil_factory.from_dims_halo(
            func=_tracer_implicit_coefficients,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "NUMBER_OF_TRACERS": number_of_tracers,
                "DTIME": config.DTIME,
                "ALP1": config.ALP1,
                "USE_TRACER_EVAP": config.USE_TRACER_EVAP,
                "USE_TRACER_SCAVEN": config.USE_TRACER_SCAVEN,
            },
        )
        self._tracer_implicit_solve = stencil_factory.from_dims_halo(
            func=_tracer_implicit_solve,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"NUMBER_OF_TRACERS": number_of_tracers, "DTIME": config.DTIME},
        )
        self._tracer_residual = stencil_factory.from_dims_halo(
            func=_tracer_residual,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"NUMBER_OF_TRACERS": number_of_tracers},
        )
        self._restore_tracer_transport_fluxes = stencil_factory.from_dims_halo(
            func=_restore_tracer_transport_fluxes,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

    def __call__(
        self,
        plume: Int,
        error: Local,
        source_level: Local,
        downdraft_start: Local,
        cloud_top: Local,
        ocean_fraction: Local,
        pressure: Local,
        cloud_pressure: Local,
        cloud_height: Local,
        cloud_temperature: Local,
        cloud_condensate: Local,
        deep_velocity: Local,
        mid_velocity: Local,
        base_mass_flux: Local,
        efficiency: Local,
        environment_flux: Local,
        updraft_flux: Local,
        updraft_entrainment: Local,
        updraft_detrainment: Local,
        stored_updraft_flux: Local,
        stored_updraft_entrainment: Local,
        stored_updraft_detrainment: Local,
        downdraft_flux: Local,
        downdraft_entrainment: Local,
        downdraft_detrainment: Local,
        updraft_rain: Local,
        downdraft_rain: Local,
        integrated_rain: Local,
        integrated_evaporation: Local,
        chemistry: Local,
        scavenging_fraction: Local,
        henry_constants: Local,
        tendency_deep: Local,
        tendency_mid: Local,
    ) -> None:
        """Compute one plume's tracer tendency and restore normalized fluxes.

        Args:
            plume: Deep or congestus plume index.
            error: Input column error codes by plume.
            source_level: Input zero-based updraft origin by plume.
            downdraft_start: Input zero-based downdraft origin by plume.
            cloud_top: Input zero-based cloud top by plume.
            ocean_fraction: Input ocean fraction.
            pressure: Input model-level pressure [hPa].
            cloud_pressure: Input cloud-level pressure [hPa].
            cloud_height: Input cloud-level height [m].
            cloud_temperature: Input updraft temperature [K].
            cloud_condensate: Input updraft condensate mixing ratio by plume.
            deep_velocity: Input deep-plume updraft speed [m s-1].
            mid_velocity: Input congestus updraft speed [m s-1].
            base_mass_flux: Input cloud-base mass flux by plume.
            efficiency: Input downdraft efficiency by plume.
            environment_flux: Input normalized environmental mass flux.
            updraft_flux: Input normalized forced updraft mass flux.
            updraft_entrainment: Input normalized forced updraft entrainment.
            updraft_detrainment: Input normalized forced updraft detrainment.
            stored_updraft_flux: Input/output saved normalized updraft flux by plume.
            stored_updraft_entrainment: Input/output saved normalized updraft entrainment by plume.
            stored_updraft_detrainment: Input/output saved normalized updraft detrainment by plume.
            downdraft_flux: Input/output normalized downdraft mass flux by plume.
            downdraft_entrainment: Input/output normalized downdraft entrainment by plume.
            downdraft_detrainment: Input/output normalized downdraft detrainment by plume.
            updraft_rain: Input/output normalized updraft rain by plume.
            downdraft_rain: Input/output normalized downdraft evaporation by plume.
            integrated_rain: Input/output normalized integrated rain by plume.
            integrated_evaporation: Input normalized integrated downdraft evaporation.
            chemistry: Input bottom-to-top environmental tracer mixing ratios.
            scavenging_fraction: Input aerosol scavenging efficiencies.
            henry_constants: Input Henry-law coefficients for each species.
            tendency_deep: Input/output deep-plume tracer tendency.
            tendency_mid: Input/output congestus tracer tendency.
        """
        # 8.1 Atmospheric Composition / Tracer Transport
        self._tracer_cloud_levels(plume, error, chemistry, self._locals.cloud)

        self._tracer_cloud_boundary(plume, error, source_level, ocean_fraction, pressure, self._locals.cloud, self._locals.boundary)

        self._tracer_updraft(
            plume,
            error,
            source_level,
            cloud_top,
            cloud_height,
            cloud_pressure,
            cloud_temperature,
            cloud_condensate,
            deep_velocity,
            mid_velocity,
            base_mass_flux,
            updraft_flux,
            updraft_entrainment,
            updraft_detrainment,
            chemistry,
            self._locals.cloud,
            self._locals.boundary,
            scavenging_fraction,
            henry_constants,
            self._locals.updraft,
            self._locals.scavenged,
            self._locals.total_scavenged,
        )

        self._tracer_downdraft(
            plume,
            error,
            downdraft_start,
            cloud_pressure,
            base_mass_flux,
            downdraft_flux,
            downdraft_entrainment,
            downdraft_detrainment,
            downdraft_rain,
            integrated_rain,
            integrated_evaporation,
            chemistry,
            self._locals.cloud,
            self._locals.total_scavenged,
            self._locals.downdraft,
            self._locals.evaporated,
        )

        self._tracer_implicit_coefficients(
            plume,
            error,
            cloud_top,
            cloud_pressure,
            base_mass_flux,
            efficiency,
            environment_flux,
            updraft_flux,
            downdraft_flux,
            chemistry,
            self._locals.updraft,
            self._locals.downdraft,
            self._locals.scavenged,
            self._locals.evaporated,
            self._locals.lower,
            self._locals.diagonal,
            self._locals.upper,
            self._locals.rhs,
        )

        if plume == constants.DEEP:
            self._tracer_implicit_solve(
                plume,
                error,
                cloud_top,
                self._locals.lower,
                self._locals.diagonal,
                self._locals.upper,
                self._locals.factor,
                self._locals.rhs,
                chemistry,
                tendency_deep,
            )

            self._tracer_residual(
                plume,
                error,
                cloud_top,
                cloud_pressure,
                base_mass_flux,
                efficiency,
                updraft_flux,
                downdraft_flux,
                self._locals.scavenged,
                self._locals.evaporated,
                self._locals.residual,
                tendency_deep,
            )

        else:
            self._tracer_implicit_solve(
                plume,
                error,
                cloud_top,
                self._locals.lower,
                self._locals.diagonal,
                self._locals.upper,
                self._locals.factor,
                self._locals.rhs,
                chemistry,
                tendency_mid,
            )

            self._tracer_residual(
                plume,
                error,
                cloud_top,
                cloud_pressure,
                base_mass_flux,
                efficiency,
                updraft_flux,
                downdraft_flux,
                self._locals.scavenged,
                self._locals.evaporated,
                self._locals.residual,
                tendency_mid,
            )

        self._restore_tracer_transport_fluxes(
            plume,
            error,
            base_mass_flux,
            integrated_rain,
            stored_updraft_flux,
            downdraft_flux,
            stored_updraft_entrainment,
            stored_updraft_detrainment,
            downdraft_entrainment,
            downdraft_detrainment,
            updraft_rain,
            downdraft_rain,
        )


def _kinetic_energy_to_heating(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    pressure: FloatField,
    u: FloatField,
    v: FloatField,
    tendency_u: FloatField,
    tendency_v: FloatField,
    tendency_t: FloatField,
    dissipated_energy: FloatFieldIJ,
    momentum_change: FloatFieldIJ,
) -> None:
    """Convert column-integrated dissipated kinetic energy to heating.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        pressure: Input cloud-level pressure [hPa].
        u: Input model-level zonal wind [m s-1].
        v: Input model-level meridional wind [m s-1].
        tendency_u: Input normalized zonal wind tendency.
        tendency_v: Input normalized meridional wind tendency.
        tendency_t: Input/output normalized temperature tendency.
        dissipated_energy: Output column-integrated kinetic energy change.
        momentum_change: Output column-integrated momentum change.
    """

    with computation(FORWARD), interval(0, 1):
        dissipated_energy = 0.0
        momentum_change = 0.0
        if error[0, 0][plume] == 0:
            level = 0
            while level <= cloud_top[0, 0][plume]:
                dp = (pressure.at(K=level) - pressure.at(K=level + 1)) * 100.0
                du = tendency_u.at(K=level)
                dv = tendency_v.at(K=level)
                dissipated_energy = dissipated_energy - (du * u.at(K=level) + dv * v.at(K=level)) * dp / MAPL_GRAV
                momentum_change = momentum_change + sqrt(du * du + dv * dv) * dp
                level += 1
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume] and momentum_change > 0.0:
            fraction = sqrt(tendency_u * tendency_u + tendency_v * tendency_v) / momentum_change
            tendency_t = tendency_t + fraction * dissipated_energy * MAPL_GRAV / constants.CP


def _ensemble_mass_flux(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    pressure: FloatField,
    scale: FloatFieldIJPlume,
    convection_fraction: FloatFieldIJ,
    diurnal_adjustment: FloatFieldIJ,
    ensemble: FloatFieldIJEnsemble,
    ensemble_precipitation: FloatFieldIJEnsemble,
    mid_closure: FloatFieldIJEnsemble,
    tendency_t: FloatField,
    tendency_vapor: FloatField,
    mass_flux: FloatFieldIJPlume,
    precipitation: FloatFieldIJPlume,
) -> None:
    """Select and limit the deep or congestus ensemble mass flux.

    Args:
        plume: Deep or congestus plume index.
        choice: Fortran closure selector, with zero meaning ensemble average.
        mass_flux_adjustment: Plume-dependent mass-flux tuning factor.
        error: Input/output error codes by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        pressure: Input cloud-level pressure [hPa].
        scale: Input scale dependence by plume.
        convection_fraction: Input convective fraction.
        diurnal_adjustment: Input diurnal mass-flux adjustment.
        ensemble: Input/output deep ensemble mass flux.
        ensemble_precipitation: Input normalized ensemble precipitation.
        mid_closure: Input congestus closure ensemble.
        tendency_t: Input normalized temperature tendency.
        tendency_vapor: Input normalized vapor tendency.
        mass_flux: Output cloud-base mass flux by plume [kg m-2 s-1].
        precipitation: Output initial precipitation by plume [kg m-2 s-1].
    """
    from __externals__ import CLOSURE_CONGESTUS, CLOSURE_DEEP, CUM_FADJ_MASSFLX_DP, CUM_FADJ_MASSFLX_MD, DTIME, MAX_TQ_TEND

    with computation(FORWARD), interval(0, 1):
        if plume == constants.DEEP:
            choice = CLOSURE_DEEP
            mass_flux_adjustment = CUM_FADJ_MASSFLX_DP
        else:
            choice = CLOSURE_CONGESTUS
            mass_flux_adjustment = CUM_FADJ_MASSFLX_MD
        mass_flux[0, 0][plume] = 0.0
        precipitation[0, 0][plume] = 0.0
        if error[0, 0][plume] == 0:
            member = 0
            while member < 16:
                if ensemble_precipitation[0, 0][member] <= 0.0:
                    ensemble[0, 0][member] = 0.0
                member += 1
            average = 0.0
            if plume == constants.DEEP:
                member = 0
                while member < 16:
                    average = average + ensemble[0, 0][member]
                    member += 1
                average = average / 16.0
            elif choice == 0:
                average = (mid_closure[0, 0][0] + mid_closure[0, 0][1] + mid_closure[0, 0][2]) / 3.0
            else:
                average = mid_closure[0, 0][choice - 1]
            flux = average * (mass_flux_adjustment + (1.0 - mass_flux_adjustment) * convection_fraction) - diurnal_adjustment
            if flux <= 0.0:
                error[0, 0][plume] = 13
                flux = 0.0
            else:
                flux = scale[0, 0][plume] * flux
                if flux == 0.0:
                    error[0, 0][plume] = 14
                elif flux > 100.0:
                    error[0, 0][plume] = 15
            if error[0, 0][plume] == 0:
                base = cloud_base[0, 0][plume]
                flux = min(flux, 100.0 * (pressure.at(K=base) - pressure.at(K=base + 1)) / (MAPL_GRAV * DTIME))
                if MAX_TQ_TEND > 0.0:
                    max_t = 0.0
                    max_q = 0.0
                    level = 0
                    while level <= cloud_top[0, 0][plume]:
                        max_t = max(max_t, abs(tendency_t.at(K=level)))
                        max_q = max(max_q, abs(tendency_vapor.at(K=level)))
                        level += 1
                    limit = flux * 86400.0 * max(max_t, (constants.XLV / constants.CP) * max_q)
                    if limit > MAX_TQ_TEND:
                        correction = MAX_TQ_TEND / limit
                        flux = flux * correction
                        member = 0
                        while member < 16:
                            ensemble[0, 0][member] = ensemble[0, 0][member] * correction
                            member += 1
                member = 0
                while member < 16:
                    ensemble[0, 0][member] = scale[0, 0][plume] * ensemble[0, 0][member]
                    member += 1
            mass_flux[0, 0][plume] = flux


def _ensemble_tendencies(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    mass_flux: FloatFieldIJPlume,
    normalized_rain: FloatField,
    tendency_t: FloatField,
    tendency_vapor: FloatField,
    tendency_condensate: FloatField,
    tendency_u: FloatField,
    tendency_v: FloatField,
    tendency_buoyancy: FloatField,
    output_t: FloatFieldPlume,
    output_vapor: FloatFieldPlume,
    output_condensate: FloatFieldPlume,
    output_u: FloatFieldPlume,
    output_v: FloatFieldPlume,
    output_buoyancy: FloatFieldPlume,
    precipitation: FloatFieldIJPlume,
) -> None:
    """Scale normalized tendencies and precipitation by cloud-base mass flux.

    Args:
        plume: Plume index.
        error: Input error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        mass_flux: Input cloud-base mass flux by plume.
        normalized_rain: Input normalized effective precipitation.
        tendency_t: Input normalized temperature tendency.
        tendency_vapor: Input normalized vapor tendency.
        tendency_condensate: Input normalized condensate tendency.
        tendency_u: Input normalized zonal wind tendency.
        tendency_v: Input normalized meridional wind tendency.
        tendency_buoyancy: Input normalized buoyancy tendency.
        output_t: Output plume temperature tendency [K s-1].
        output_vapor: Output plume vapor tendency [kg kg-1 s-1].
        output_condensate: Output plume condensate tendency [kg kg-1 s-1].
        output_u: Output plume zonal wind tendency [m s-2].
        output_v: Output plume meridional wind tendency [m s-2].
        output_buoyancy: Output plume buoyancy tendency.
        precipitation: Input/output precipitation by plume [kg m-2 s-1].
    """
    with computation(FORWARD), interval(0, -1):
        output_t[0, 0, 0][plume] = 0.0
        output_vapor[0, 0, 0][plume] = 0.0
        output_condensate[0, 0, 0][plume] = 0.0
        output_u[0, 0, 0][plume] = 0.0
        output_v[0, 0, 0][plume] = 0.0
        output_buoyancy[0, 0, 0][plume] = 0.0
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            flux = mass_flux[0, 0][plume]
            precipitation[0, 0][plume] = precipitation[0, 0][plume] + normalized_rain * flux
            output_t[0, 0, 0][plume] = tendency_t * flux
            output_vapor[0, 0, 0][plume] = tendency_vapor * flux
            output_condensate[0, 0, 0][plume] = tendency_condensate * flux
            output_u[0, 0, 0][plume] = tendency_u * flux
            output_v[0, 0, 0][plume] = tendency_v * flux
            output_buoyancy[0, 0, 0][plume] = tendency_buoyancy * flux


def _rain_evaporation_below_cloud_base(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    pressure: FloatField,
    surface_pressure: FloatFieldIJ,
    environment_vapor: FloatField,
    saturation_vapor: FloatField,
    updraft_rain: FloatFieldPlume,
    downdraft_rain: FloatFieldPlume,
    mass_flux: FloatFieldIJPlume,
    efficiency: FloatFieldIJPlume,
    precipitation: FloatFieldIJPlume,
    output_t: FloatFieldPlume,
    output_vapor: FloatFieldPlume,
    output_buoyancy: FloatFieldPlume,
    precipitation_flux: FloatField,
    evaporation_flux: FloatField,
    evaporation_below_cloud: FloatField,
) -> None:
    """Compute descending precipitation and evaporation below cloud base.

    Args:
        plume: Deep or congestus plume index.
        error: Input error codes by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        pressure: Input cloud-level pressure [hPa].
        surface_pressure: Input surface pressure [hPa].
        environment_vapor: Input forced cloud-level vapor [kg kg-1].
        saturation_vapor: Input cloud-level saturation vapor [kg kg-1].
        updraft_rain: Input normalized precipitation by plume.
        downdraft_rain: Input normalized evaporation by plume.
        mass_flux: Input cloud-base mass flux by plume.
        efficiency: Input downdraft efficiency by plume.
        precipitation: Input/output plume precipitation [kg m-2 s-1].
        output_t: Input/output plume temperature tendency [K s-1].
        output_vapor: Input/output plume vapor tendency [kg kg-1 s-1].
        output_buoyancy: Input/output plume buoyancy tendency.
        precipitation_flux: Output precipitation flux [kg m-2 s-1].
        evaporation_flux: Output accumulated evaporation flux [kg m-2 s-1].
        evaporation_below_cloud: Input/output local evaporation flux [kg m-2 s-1].
    """

    with computation(PARALLEL), interval(...):
        precipitation_flux = 0.0
        evaporation_flux = 0.0
    with computation(BACKWARD), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            dp = 100.0 * (pressure - pressure[0, 0, 1])
            rain = mass_flux[0, 0][plume] * (updraft_rain[0, 0, 0][plume] + efficiency[0, 0][plume] * downdraft_rain[0, 0, 0][plume])
            evap = 0.0
            if K <= cloud_base[0, 0][plume]:
                deficit = max(0.0, 0.85 * saturation_vapor - environment_vapor)
                evap = 0.05 * 5.44e-4 * deficit * (sqrt(pressure / surface_pressure) / 5.09e-3 * precipitation_flux[0, 0, 1] / 0.05) ** 0.5777
                evap = min(evap * dp / MAPL_GRAV, 0.9999 * (rain + precipitation_flux[0, 0, 1]))
            evaporation_below_cloud = evap
            precipitation_flux = max(0.0, precipitation_flux[0, 0, 1] - evap + rain)
            evaporation_flux = max(0.0, evaporation_flux[0, 0, 1] + evap - mass_flux[0, 0][plume] * efficiency[0, 0][plume] * downdraft_rain[0, 0, 0][plume])
            dq = evap * MAPL_GRAV / dp
            dt = -evap * MAPL_GRAV / dp * (constants.XLV / constants.CP)
            output_vapor[0, 0, 0][plume] = output_vapor[0, 0, 0][plume] + dq
            output_t[0, 0, 0][plume] = output_t[0, 0, 0][plume] + dt
            output_buoyancy[0, 0, 0][plume] = output_buoyancy[0, 0, 0][plume] + constants.CP * dt + constants.XLV * dq
            precipitation[0, 0][plume] = precipitation[0, 0][plume] - evap


def _plume_diagnostics(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    pressure: FloatField,
    height: FloatField,
    cloud_energy: FloatField,
    updraft_vapor: FloatField,
    mass_flux: FloatFieldIJPlume,
    precipitation: FloatFieldIJPlume,
    precipitation_flux: FloatField,
    evaporation_flux: FloatField,
    accumulated_evaporation: FloatField,
    deep_precipitation_flux: FloatField,
    updraft_temperature: FloatFieldPlume,
    subsidence_energy: FloatField,
    subsidence_vapor: FloatField,
    subsidence_temperature: FloatField,
    initial_work: FloatFieldIJ,
    forced_work: FloatFieldIJ,
    output_initial_work: FloatFieldIJ,
    output_forced_work: FloatFieldIJ,
    precipitation_rate: FloatFieldIJ,
) -> None:
    """Update diagnostics and the driver-loop precipitation accumulation.

    Args:
        plume: Deep or congestus plume index.
        error: Input error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        pressure: Input cloud-level pressure [hPa].
        height: Input cloud-level height [m].
        cloud_energy: Input forced updraft energy [J kg-1].
        updraft_vapor: Input forced updraft vapor [kg kg-1].
        mass_flux: Input cloud-base mass flux by plume.
        precipitation: Input plume precipitation [kg m-2 s-1].
        precipitation_flux: Input precipitation flux [kg m-2 s-1].
        evaporation_flux: Input integrated evaporation flux [kg m-2 s-1].
        accumulated_evaporation: Input/output summed evaporation tendency.
        deep_precipitation_flux: Input/output deep-plume precipitation flux.
        updraft_temperature: Input/output plume updraft temperature [K].
        subsidence_energy: Input/output scaled energy subsidence.
        subsidence_vapor: Input/output scaled vapor subsidence.
        subsidence_temperature: Input/output scaled temperature subsidence.
        initial_work: Input initial cloud work [J kg-1].
        forced_work: Input forced cloud work [J kg-1].
        output_initial_work: Input/output deep initial cloud-work diagnostic.
        output_forced_work: Input/output deep forced cloud-work diagnostic.
        precipitation_rate: Input/output summed plume precipitation [kg m-2 s-1].
    """

    with computation(PARALLEL), interval(...):
        subsidence_energy = mass_flux[0, 0][plume] * subsidence_energy
        subsidence_vapor = mass_flux[0, 0][plume] * subsidence_vapor
        subsidence_temperature = mass_flux[0, 0][plume] * subsidence_temperature
        if error[0, 0][plume] == 0 and plume == constants.DEEP and K <= cloud_top[0, 0][plume] + 1:
            deep_precipitation_flux = precipitation_flux
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0:
            updraft_temperature[0, 0, 0][plume] = (1.0 / constants.CP) * (cloud_energy - MAPL_GRAV * height - constants.XLV * updraft_vapor)
            if K <= cloud_top[0, 0][plume]:
                dp = 100.0 * (pressure - pressure[0, 0, 1])
                accumulated_evaporation = accumulated_evaporation + evaporation_flux * MAPL_GRAV / dp
    with computation(FORWARD), interval(0, 1):
        # GF2020 driver: accumulate precipitation inside the plume loop.
        precipitation_rate = precipitation_rate + precipitation[0, 0][plume]
        if plume == constants.DEEP:
            output_initial_work = 0.0
            output_forced_work = 0.0
            if error[0, 0][plume] == 0:
                output_initial_work = initial_work
                output_forced_work = forced_work


class GridScaleFeedbacksAndChemistryTransport(NDSLRuntime):
    """Section 8 grid-scale feedbacks for deep and congestus plumes."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory, config: GFConfig, scheme_config: GF2020CumulusParameterizationConfig) -> None:
        """Allocate scratch and compile the grid-scale feedback stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate column scratch.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)
        self._config = config
        self._scheme_config = scheme_config
        self._locals = GridScaleFeedbackLocals.make_locals(quantity_factory)
        self._kinetic_energy_to_heating = stencil_factory.from_dims_halo(
            func=_kinetic_energy_to_heating,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._ensemble_mass_flux = stencil_factory.from_dims_halo(
            func=_ensemble_mass_flux,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "CUM_FADJ_MASSFLX_MD": scheme_config.physics.CUM_FADJ_MASSFLX[constants.MID],
                "CUM_FADJ_MASSFLX_DP": scheme_config.physics.CUM_FADJ_MASSFLX[constants.DEEP],
                "CLOSURE_CONGESTUS": config.CLOSURE_CONGESTUS,
                "CLOSURE_DEEP": config.CLOSURE_DEEP,
                "DTIME": config.DTIME,
                "MAX_TQ_TEND": scheme_config.general.MAX_TQ_TEND,
            },
        )
        self._ensemble_tendencies = stencil_factory.from_dims_halo(func=_ensemble_tendencies, compute_dims=[I_DIM, J_DIM, K_DIM])
        self._rain_evaporation_below_cloud_base = stencil_factory.from_dims_halo(
            func=_rain_evaporation_below_cloud_base,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._plume_diagnostics = stencil_factory.from_dims_halo(
            func=_plume_diagnostics,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

    def __call__(
        self,
        plume: Int,
        error: Local,
        cloud_base: Local,
        cloud_top: Local,
        cloud_pressure: Local,
        cloud_height: Local,
        u: Local,
        v: Local,
        cloud_energy: Local,
        updraft_vapor: Local,
        environment_vapor: Local,
        saturation_vapor: Local,
        surface_pressure: Local,
        convection_fraction: Local,
        scale: Local,
        diurnal_adjustment: Local,
        ensemble: Local,
        ensemble_precipitation: Local,
        mid_closure: Local,
        normalized_rain: Local,
        updraft_rain: Local,
        downdraft_rain: Local,
        efficiency: Local,
        tendency_t: Local,
        tendency_vapor: Local,
        tendency_condensate: Local,
        tendency_u: Local,
        tendency_v: Local,
        tendency_buoyancy: Local,
        mass_flux: Local,
        precipitation: Local,
        output_t: Local,
        output_vapor: Local,
        output_condensate: Local,
        output_u: Local,
        output_v: Local,
        output_buoyancy: Local,
        precipitation_flux: Local,
        evaporation_flux: Local,
        evaporation_below_cloud: Local,
        accumulated_evaporation: Local,
        deep_precipitation_flux: Local,
        updraft_temperature: Local,
        subsidence_energy: Local,
        subsidence_vapor: Local,
        subsidence_temperature: Local,
        initial_work: Local,
        forced_work: Local,
        output_initial_work: Local,
        output_forced_work: Local,
        precipitation_rate: Local,
    ) -> None:
        """Calculate grid-scale feedback and accumulate driver-loop outputs.

        Args:
            plume: Deep or congestus plume index.
            error: Input/output column error codes by plume.
            cloud_base: Input zero-based cloud base by plume.
            cloud_top: Input zero-based cloud top by plume.
            cloud_pressure: Input cloud-level pressure [hPa].
            cloud_height: Input cloud-level height [m].
            u: Input model-level zonal wind [m s-1].
            v: Input model-level meridional wind [m s-1].
            cloud_energy: Input forced updraft energy [J kg-1].
            updraft_vapor: Input forced updraft vapor [kg kg-1].
            environment_vapor: Input forced environmental cloud-level vapor [kg kg-1].
            saturation_vapor: Input cloud-level saturation vapor [kg kg-1].
            surface_pressure: Input surface pressure [hPa].
            convection_fraction: Input convective fraction.
            scale: Input scale dependence by plume.
            diurnal_adjustment: Input diurnal mass-flux adjustment.
            ensemble: Input/output deep mass-flux ensemble.
            ensemble_precipitation: Input normalized precipitation ensemble.
            mid_closure: Input congestus closure ensemble.
            normalized_rain: Input normalized effective precipitation.
            updraft_rain: Input normalized updraft precipitation by plume.
            downdraft_rain: Input normalized downdraft evaporation by plume.
            efficiency: Input downdraft efficiency by plume.
            tendency_t: Input/output normalized temperature tendency.
            tendency_vapor: Input normalized vapor tendency.
            tendency_condensate: Input normalized condensate tendency.
            tendency_u: Input normalized zonal wind tendency.
            tendency_v: Input normalized meridional wind tendency.
            tendency_buoyancy: Input normalized buoyancy tendency.
            mass_flux: Output cloud-base mass flux by plume [kg m-2 s-1].
            precipitation: Output plume precipitation [kg m-2 s-1].
            output_t: Output plume temperature tendency [K s-1].
            output_vapor: Output plume vapor tendency [kg kg-1 s-1].
            output_condensate: Output plume condensate tendency [kg kg-1 s-1].
            output_u: Output plume zonal wind tendency [m s-2].
            output_v: Output plume meridional wind tendency [m s-2].
            output_buoyancy: Output plume buoyancy tendency.
            precipitation_flux: Output precipitation flux [kg m-2 s-1].
            evaporation_flux: Output accumulated evaporation flux [kg m-2 s-1].
            evaporation_below_cloud: Input/output local evaporation flux [kg m-2 s-1].
            accumulated_evaporation: Input/output summed evaporation tendency.
            deep_precipitation_flux: Input/output deep precipitation flux.
            updraft_temperature: Input/output plume temperature [K].
            subsidence_energy: Input/output scaled energy subsidence.
            subsidence_vapor: Input/output scaled vapor subsidence.
            subsidence_temperature: Input/output scaled temperature subsidence.
            initial_work: Input initial cloud work [J kg-1].
            forced_work: Input forced cloud work [J kg-1].
            output_initial_work: Input/output deep initial cloud-work diagnostic.
            output_forced_work: Input/output deep forced cloud-work diagnostic.
            precipitation_rate: Input/output summed plume precipitation [kg m-2 s-1].
        """
        # 8. Grid-scale feedbacks & chemistry transport.
        self._kinetic_energy_to_heating(
            plume,
            error,
            cloud_top,
            cloud_pressure,
            u,
            v,
            tendency_u,
            tendency_v,
            tendency_t,
            self._locals.dissipated_energy,
            self._locals.momentum_change,
        )

        self._ensemble_mass_flux(
            plume,
            error,
            cloud_base,
            cloud_top,
            cloud_pressure,
            scale,
            convection_fraction,
            diurnal_adjustment,
            ensemble,
            ensemble_precipitation,
            mid_closure,
            tendency_t,
            tendency_vapor,
            mass_flux,
            precipitation,
        )

        self._ensemble_tendencies(
            plume,
            error,
            cloud_top,
            mass_flux,
            normalized_rain,
            tendency_t,
            tendency_vapor,
            tendency_condensate,
            tendency_u,
            tendency_v,
            tendency_buoyancy,
            output_t,
            output_vapor,
            output_condensate,
            output_u,
            output_v,
            output_buoyancy,
            precipitation,
        )

        self._rain_evaporation_below_cloud_base(
            plume,
            error,
            cloud_base,
            cloud_top,
            cloud_pressure,
            surface_pressure,
            environment_vapor,
            saturation_vapor,
            updraft_rain,
            downdraft_rain,
            mass_flux,
            efficiency,
            precipitation,
            output_t,
            output_vapor,
            output_buoyancy,
            precipitation_flux,
            evaporation_flux,
            evaporation_below_cloud,
        )

        self._plume_diagnostics(
            plume,
            error,
            cloud_top,
            cloud_pressure,
            cloud_height,
            cloud_energy,
            updraft_vapor,
            mass_flux,
            precipitation,
            precipitation_flux,
            evaporation_flux,
            accumulated_evaporation,
            deep_precipitation_flux,
            updraft_temperature,
            subsidence_energy,
            subsidence_vapor,
            subsidence_temperature,
            initial_work,
            forced_work,
            output_initial_work,
            output_forced_work,
            precipitation_rate,
        )
