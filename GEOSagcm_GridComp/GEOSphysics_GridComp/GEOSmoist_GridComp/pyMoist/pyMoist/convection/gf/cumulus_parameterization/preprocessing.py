import dataclasses

import numpy as np
from ndsl import Local, LocalState, NDSLRuntime, Quantity, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.gt4py import BACKWARD, FORWARD, IJ, IJK, PARALLEL, Field, K, computation, floor, interval, sqrt
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ
from ndsl.stencils.basic_operations import set_value
from ndsl.stencils.basic_operations_2d import copy_2d, set_value_2d

from pyMoist.constants import MAPL_CP, MAPL_GRAV, MAPL_P00, MAPL_RGAS, MAPL_VIREPS
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.locals import CumulusParameterizationLocals, CumulusParameterizationTracerLocals
from pyMoist.convection_tracers import FloatField_ConvectionTracers

FloatFieldIJPlume = Field[IJ, (Float, constants.NUMBER_OF_PLUMES)]
IntFieldIJPlume = Field[IJ, (Int, constants.NUMBER_OF_PLUMES)]
FloatFieldPlume = Field[IJK, (Float, constants.NUMBER_OF_PLUMES)]


def _zero_integer(field: IntFieldIJ) -> None:
    """Initialize the column-selection field to zero.

    Args:
        field: Output column-selection field.
    """
    with computation(FORWARD), interval(0, 1):
        field = 0


def _zero_integer_plumes(field: IntFieldIJPlume) -> None:  # type: ignore
    """Initialize a two-dimensional integer plume-tracking field.

    Args:
        field: Output column and plume field.
    """
    with computation(FORWARD), interval(0, 1):
        field[0, 0][0] = 0  # type: ignore
        field[0, 0][1] = 0  # type: ignore
        field[0, 0][2] = 0  # type: ignore


def _zero_real_plumes_2d(field: FloatFieldIJPlume) -> None:  # type: ignore
    """Initialize a two-dimensional real plume-tracking field.

    Args:
        field: Output column and plume field.
    """
    with computation(FORWARD), interval(0, 1):
        field[0, 0][0] = 0.0  # type: ignore
        field[0, 0][1] = 0.0  # type: ignore
        field[0, 0][2] = 0.0  # type: ignore


def _zero_real_plumes_3d(field: FloatFieldPlume) -> None:  # type: ignore
    """Initialize a three-dimensional real plume-tracking field.

    Args:
        field: Output layer and plume field.
    """
    with computation(PARALLEL), interval(...):
        field[0, 0, 0][0] = 0.0  # type: ignore
        field[0, 0, 0][1] = 0.0  # type: ignore
        field[0, 0, 0][2] = 0.0  # type: ignore


def _surface_inputs(
    t: FloatField,
    vapor: FloatField,
    p_interface: FloatField,
    t_2m: FloatFieldIJ,
    land_fraction: FloatFieldIJ,
    area: FloatFieldIJ,
    evaporation: FloatFieldIJ,
    sensible_heat_flux: FloatFieldIJ,
    surface_geopotential: FloatFieldIJ,
    pbl_level_host: FloatFieldIJ,
    precipitable_water: FloatFieldIJ,
    saturation_precipitable_water: FloatFieldIJ,
    t_2m_max: Float,
    aerosol_optical_thickness: FloatFieldIJ,
    surface_t: FloatFieldIJ,
    surface_moisture_flux: FloatFieldIJ,
    surface_heat_flux: FloatFieldIJ,
    topography: FloatFieldIJ,
    ocean_fraction: FloatFieldIJ,
    grid_length: FloatFieldIJ,
    pbl_level: IntFieldIJ,
    column_saturation: FloatFieldIJ,
) -> None:
    """Map surface inputs to the GF driver.

    Args:
        t: Host temperature at layer centers [K], top to bottom.
        vapor: Host water-vapor mixing ratio [kg kg-1].
        p_interface: Host interface pressure [Pa].
        t_2m: Two-meter temperature [K].
        land_fraction: Land fraction.
        area: Adjusted grid-cell area [m2].
        evaporation: Surface moisture flux [kg m-2 s-1].
        sensible_heat_flux: Surface sensible heat flux [W m-2].
        surface_geopotential: Surface geopotential [m2 s-2].
        pbl_level_host: One-based host boundary-layer level; zero means unset.
        precipitable_water: Column-integrated water vapor [kg m-2].
        saturation_precipitable_water: Saturation column water vapor [kg m-2].
        t_2m_max: Maximum two-meter temperature over the Fortran horizontal domain [K].
        aerosol_optical_thickness: Output aerosol optical thickness.
        surface_t: Output surface temperature [K].
        surface_moisture_flux: Output surface moisture flux [kg m-2 s-1].
        surface_heat_flux: Output kinematic sensible heat flux [K m s-1].
        topography: Output surface height [m].
        ocean_fraction: Output ocean fraction.
        grid_length: Output horizontal scale [m].
        pbl_level: Output zero-based boundary-layer level, bottom to top.
        column_saturation: Output column saturation when the convection tracer is enabled.
    """
    from __externals__ import CONVECTION_TRACER, SINGLE_COLUMN, k_end

    with computation(FORWARD), interval(0, 1):
        aerosol_optical_thickness = 0.1
        if t_2m_max < 1.0e-6:
            surface_t = t.at(K=k_end)
        else:
            surface_t = t_2m
        surface_moisture_flux = evaporation
        surface_heat_flux = sensible_heat_flux / (1004.0 * p_interface.at(K=k_end + 1) / (287.04 * t.at(K=k_end) * (1.0 + 0.608 * vapor.at(K=k_end))))
        topography = surface_geopotential / MAPL_GRAV
        ocean_fraction = 1.0 - land_fraction
        if SINGLE_COLUMN:
            grid_length = 100000.0
        else:
            grid_length = sqrt(area)
        if pbl_level_host >= 0.0:
            rounded_level = int(floor(pbl_level_host + 0.5))
        else:
            rounded_level = -int(floor(-pbl_level_host + 0.5))
        if rounded_level != 0:
            pbl_level = k_end + 1 - rounded_level
        else:
            pbl_level = 0
        if CONVECTION_TRACER == 1:
            column_saturation = max(
                0.0,
                min(1.0, precipitable_water / (1.0e-6 + saturation_precipitable_water)),
            )


def _dynamics_geometry(
    p_interface: FloatField,
    t: FloatField,
    vapor: FloatField,
    p: FloatField,
    mass: FloatField,
    layer_height: FloatField,
    edge_height: FloatField,
) -> None:
    """Reconstruct dynamics-time pressure, mass and hydrostatic heights.

    Args:
        p_interface: Dynamics-time interface pressure [Pa], top to bottom.
        t: Dynamics-time layer temperature [K].
        vapor: Dynamics-time water-vapor mixing ratio [kg kg-1].
        p: Output layer pressure [Pa].
        mass: Output layer mass [kg m-2].
        layer_height: Output height at layer centers [m].
        edge_height: Output interface height [m], relative to the surface.
    """
    with computation(PARALLEL), interval(...):
        p = 0.5 * (p_interface + p_interface[0, 0, 1])
        mass = (p_interface[0, 0, 1] - p_interface) * (1.0 / MAPL_GRAV)

    with computation(BACKWARD), interval(-1, None):
        pk = (p / MAPL_P00) ** (MAPL_RGAS / MAPL_CP)
        pke_lower = (p_interface[0, 0, 1] / MAPL_P00) ** (MAPL_RGAS / MAPL_CP)
        pke_upper = (p_interface / MAPL_P00) ** (MAPL_RGAS / MAPL_CP)
        virtual_theta = (t / pk) * (1.0 + MAPL_VIREPS * vapor)
        layer_height = (MAPL_CP / MAPL_GRAV) * (pke_lower - pk) * virtual_theta
        edge_height = layer_height + (MAPL_CP / MAPL_GRAV) * (pk - pke_upper) * virtual_theta

    with computation(BACKWARD), interval(0, -1):
        pk = (p / MAPL_P00) ** (MAPL_RGAS / MAPL_CP)
        pke_lower = (p_interface[0, 0, 1] / MAPL_P00) ** (MAPL_RGAS / MAPL_CP)
        pke_upper = (p_interface / MAPL_P00) ** (MAPL_RGAS / MAPL_CP)
        virtual_theta = (t / pk) * (1.0 + MAPL_VIREPS * vapor)
        layer_height = edge_height[0, 0, 1] + (MAPL_CP / MAPL_GRAV) * (pke_lower - pk) * virtual_theta
        edge_height = layer_height + (MAPL_CP / MAPL_GRAV) * (pk - pke_upper) * virtual_theta


def _zero_surface_height(edge_height: FloatField) -> None:
    """Set the surface interface of the dynamics-time height field to zero.

    Args:
        edge_height: Output interface heights [m]; only the surface is written.
    """
    with computation(PARALLEL), interval(-1, None):
        edge_height = 0.0


def _environment(
    t: FloatField,
    p: FloatField,
    vapor: FloatField,
    u: FloatField,
    v: FloatField,
    omega: FloatField,
    layer_height: FloatField,
    edge_height: FloatField,
    mass: FloatField,
    diffusivity: FloatField,
    current_vapor: FloatField,
    activated_liquid: FloatField,
    large_scale_liquid: FloatField,
    convective_liquid: FloatField,
    large_scale_ice: FloatField,
    convective_ice: FloatField,
    large_scale_cloud_fraction: FloatField,
    convective_cloud_fraction: FloatField,
    convection_tracer: FloatField,
    w_deep: FloatField,
    w_mid: FloatField,
    w_shallow: FloatField,
    dt_dt_dynamics: FloatField,
    vapor_dynamics: FloatField,
    dt_dt_shortwave: FloatField,
    dt_dt_longwave: FloatField,
    dt_dt_boundary_layer: FloatField,
    vapor_boundary_layer: FloatField,
    out_t: FloatField,
    out_p: FloatField,
    out_vapor: FloatField,
    out_current_vapor: FloatField,
    out_u: FloatField,
    out_v: FloatField,
    out_omega: FloatField,
    out_layer_height: FloatField,
    out_edge_height: FloatField,
    out_mass: FloatField,
    out_diffusivity: FloatField,
    ccn: FloatField,
    liquid: FloatField,
    ice: FloatField,
    cloud_fraction: FloatField,
    buoyancy_excess: FloatField,
    out_w_deep: FloatField,
    out_w_mid: FloatField,
    out_w_shallow: FloatField,
    grid_forcing_t: FloatField,
    grid_forcing_vapor: FloatField,
    advective_forcing_t: FloatField,
    subgrid_forcing_t: FloatField,
    subgrid_forcing_vapor: FloatField,
    dz: FloatField,
    air_density: FloatField,
) -> None:
    """Map the chosen host environment into bottom-to-top GF driver fields.

    Args:
        t: Selected layer temperature [K].
        p: Selected layer pressure [Pa].
        vapor: Selected water-vapor mixing ratio [kg kg-1].
        u: Selected zonal wind [m s-1].
        v: Selected meridional wind [m s-1].
        omega: Current pressure vertical velocity [Pa s-1].
        layer_height: Selected layer height above the surface [m].
        edge_height: Selected interface height above the surface [m].
        mass: Selected layer mass [kg m-2].
        diffusivity: Host scalar diffusivity [m2 s-1].
        current_vapor: Current water-vapor mixing ratio [kg kg-1].
        activated_liquid: Activated droplet concentration [m-3].
        large_scale_liquid: Large-scale cloud liquid [kg kg-1].
        convective_liquid: Convective cloud liquid [kg kg-1].
        large_scale_ice: Large-scale cloud ice [kg kg-1].
        convective_ice: Convective cloud ice [kg kg-1].
        large_scale_cloud_fraction: Large-scale cloud fraction.
        convective_cloud_fraction: Convective cloud fraction.
        convection_tracer: Cold-pool memory tracer.
        w_deep: Deep-plume subgrid vertical velocity [m s-1].
        w_mid: Congestus-plume subgrid vertical velocity [m s-1].
        w_shallow: Shallow-plume subgrid vertical velocity [m s-1].
        dt_dt_dynamics: Dynamical temperature tendency [K s-1].
        vapor_dynamics: Dynamical vapor tendency [kg kg-1 s-1].
        dt_dt_shortwave: Shortwave heating [K s-1].
        dt_dt_longwave: Longwave heating [K s-1].
        dt_dt_boundary_layer: Boundary-layer temperature tendency [K s-1].
        vapor_boundary_layer: Boundary-layer vapor tendency [kg kg-1 s-1].
        out_t: Output bottom-to-top temperature [K].
        out_p: Output bottom-to-top pressure [Pa].
        out_vapor: Output bottom-to-top selected vapor [kg kg-1].
        out_current_vapor: Output bottom-to-top current vapor [kg kg-1].
        out_u: Output bottom-to-top zonal wind [m s-1].
        out_v: Output bottom-to-top meridional wind [m s-1].
        out_omega: Output bottom-to-top pressure velocity [Pa s-1].
        out_layer_height: Output bottom-to-top layer height [m].
        out_edge_height: Output bottom-to-top lower-interface height [m].
        out_mass: Output bottom-to-top layer mass [kg m-2].
        out_diffusivity: Output bottom-to-top scalar diffusivity [m2 s-1].
        ccn: Output bottom-to-top CCN concentration [cm-3], clipped to [100, 5000].
        liquid: Output bottom-to-top total cloud liquid [kg kg-1].
        ice: Output bottom-to-top total cloud ice [kg kg-1].
        cloud_fraction: Output bottom-to-top total cloud fraction.
        buoyancy_excess: Output bottom-to-top convection tracer, or zero when disabled.
        out_w_deep: Output bottom-to-top deep-plume vertical velocity [m s-1].
        out_w_mid: Output bottom-to-top congestus-plume vertical velocity [m s-1].
        out_w_shallow: Output bottom-to-top shallow-plume vertical velocity [m s-1].
        grid_forcing_t: Output bottom-to-top grid-scale temperature forcing [K s-1].
        grid_forcing_vapor: Output bottom-to-top grid-scale vapor forcing [kg kg-1 s-1].
        advective_forcing_t: Output bottom-to-top advective temperature forcing [K s-1].
        subgrid_forcing_t: Output bottom-to-top boundary-layer temperature forcing [K s-1].
        subgrid_forcing_vapor: Output bottom-to-top boundary-layer vapor forcing [kg kg-1 s-1].
        dz: Output host-order layer thickness [m].
        air_density: Output host-order air density [kg m-3].
    """
    from __externals__ import CONVECTION_TRACER, DYNAMICS, k_end

    with computation(PARALLEL), interval(...):
        dz = -(edge_height[0, 0, 1] - edge_height)
        air_density = p / (287.04 * t * (1.0 + 0.608 * vapor))
        out_t = t.at(K=k_end - K)
        out_p = p.at(K=k_end - K)
        out_vapor = vapor.at(K=k_end - K)
        out_current_vapor = current_vapor.at(K=k_end - K)
        out_u = u.at(K=k_end - K)
        out_v = v.at(K=k_end - K)
        out_omega = omega.at(K=k_end - K)
        out_layer_height = layer_height.at(K=k_end - K)
        out_edge_height = edge_height.at(K=k_end + 1 - K)
        out_mass = mass.at(K=k_end - K)
        out_diffusivity = diffusivity.at(K=k_end - K)
        ccn = max(100.0, min(5000.0, activated_liquid.at(K=k_end - K) * 1.0e-6))
        liquid = large_scale_liquid.at(K=k_end - K) + convective_liquid.at(K=k_end - K)
        ice = large_scale_ice.at(K=k_end - K) + convective_ice.at(K=k_end - K)
        cloud_fraction = large_scale_cloud_fraction.at(K=k_end - K) + convective_cloud_fraction.at(K=k_end - K)
        if CONVECTION_TRACER == 1:
            buoyancy_excess = convection_tracer.at(K=k_end - K)
        else:
            buoyancy_excess = 0.0
        out_w_deep = w_deep.at(K=k_end - K)
        out_w_mid = w_mid.at(K=k_end - K)
        out_w_shallow = w_shallow.at(K=k_end - K)
        if DYNAMICS:
            grid_forcing_t = dt_dt_dynamics.at(K=k_end - K) + dt_dt_shortwave.at(K=k_end - K) + dt_dt_longwave.at(K=k_end - K)
            grid_forcing_vapor = vapor_dynamics.at(K=k_end - K)
            advective_forcing_t = dt_dt_dynamics.at(K=k_end - K)
            subgrid_forcing_t = dt_dt_boundary_layer.at(K=k_end - K)
            subgrid_forcing_vapor = vapor_boundary_layer.at(K=k_end - K)
        else:
            grid_forcing_t = 0.0
            grid_forcing_vapor = 0.0
            advective_forcing_t = 0.0
            subgrid_forcing_t = 0.0
            subgrid_forcing_vapor = 0.0


def _surface_pressure(p_interface: FloatField, surface_pressure: FloatFieldIJ) -> None:
    """Copy the selected environment's surface pressure.

    Args:
        p_interface: Input top-to-bottom interface pressure [Pa].
        surface_pressure: Output surface pressure [Pa].
    """
    from __externals__ import k_end

    with computation(FORWARD), interval(0, 1):
        surface_pressure = p_interface.at(K=k_end + 1)


def _map_coordinates(
    longitude: FloatFieldIJ,
    latitude: FloatFieldIJ,
    out_longitude: FloatFieldIJ,
    out_latitude: FloatFieldIJ,
) -> None:
    """Convert host coordinates from radians to GF driver degrees.

    Args:
        longitude: Input longitude [radians].
        latitude: Input latitude [radians].
        out_longitude: Output longitude [degrees].
        out_latitude: Output latitude [degrees].
    """
    with computation(FORWARD), interval(0, 1):
        out_longitude = longitude * 180.0 / 3.14159
        out_latitude = latitude * 180.0 / 3.14159


def _zero_chemistry(field: FloatField_ConvectionTracers) -> None:
    """Zero all species in a bottom-to-top chemistry workspace.

    Args:
        field: Output chemistry field, with an extra tracer dimension.
    """
    from __externals__ import NUMBER_OF_TRACERS

    with computation(PARALLEL), interval(...):
        tracer = 0
        while tracer < NUMBER_OF_TRACERS:
            field[0, 0, 0][tracer] = 0.0
            tracer += 1


def _map_chemistry(
    tracers: FloatField_ConvectionTracers,
    chemistry: FloatField_ConvectionTracers,
) -> None:
    """Flip host tracers into the GF driver and apply its lower bound.

    Args:
        tracers: Host-order chemistry mixing ratios with an extra tracer dimension.
        chemistry: Output bottom-to-top chemistry mixing ratios.
    """
    from __externals__ import MIN_TRACER, NUMBER_OF_TRACERS, k_end

    with computation(PARALLEL), interval(...):
        tracer = 0
        while tracer < NUMBER_OF_TRACERS:
            chemistry[0, 0, 0][tracer] = max(tracers.at(K=k_end - K, ddim=[tracer]), MIN_TRACER)
            tracer += 1


def _load_environment(
    t: FloatField,
    vapor: FloatField,
    current_vapor: FloatField,
    pressure: FloatField,
    height: FloatField,
    topography: FloatFieldIJ,
    u: FloatField,
    v: FloatField,
    mass: FloatField,
    omega: FloatField,
    buoyancy: FloatField,
    advective_t: FloatField,
    forcing_vapor: FloatField,
    ice: FloatField,
    liquid: FloatField,
    cloud_fraction: FloatField,
    out_t: FloatField,
    out_vapor: FloatField,
    out_current_vapor: FloatField,
    out_pressure: FloatField,
    out_height: FloatField,
    out_density: FloatField,
    out_u: FloatField,
    out_v: FloatField,
    out_mass: FloatField,
    out_omega: FloatField,
    out_buoyancy: FloatField,
    out_t_advected: FloatField,
    out_vapor_advected: FloatField,
    out_tke: FloatField,
    out_precipitation: FloatField,
    out_ice: FloatField,
    out_liquid: FloatField,
    out_cloud_fraction: FloatField,
) -> None:
    """Load GF2020_DRV profiles on all but the topmost level.

    All profiles are indexed bottom to top. Microphysics outputs are written
    only when subsidence transport is enabled.

    Args:
        t: Input temperature [K].
        vapor: Input selected-environment water vapor [kg kg-1].
        current_vapor: Input current water vapor [kg kg-1].
        pressure: Input pressure [Pa].
        height: Input layer height above the surface [m].
        topography: Input surface height [m].
        u: Input zonal wind [m s-1].
        v: Input meridional wind [m s-1].
        mass: Input layer mass [kg m-2].
        omega: Input pressure velocity [Pa s-1].
        buoyancy: Input buoyancy-excess tracer.
        advective_t: Input advective temperature forcing [K s-1].
        forcing_vapor: Input grid-scale vapor forcing [kg kg-1 s-1].
        ice: Input resolved cloud ice [kg kg-1].
        liquid: Input resolved cloud liquid [kg kg-1].
        cloud_fraction: Input resolved cloud fraction.
        out_t: Output driver temperature [K].
        out_vapor: Output driver water vapor [kg kg-1].
        out_current_vapor: Output current water vapor [kg kg-1].
        out_pressure: Output driver pressure [hPa].
        out_height: Output absolute layer height [m].
        out_density: Output air density [kg m-3].
        out_u: Output zonal wind [m s-1].
        out_v: Output meridional wind [m s-1].
        out_mass: Output layer mass [kg m-2].
        out_omega: Output pressure velocity [Pa s-1].
        out_buoyancy: Output buoyancy-excess tracer.
        out_t_advected: Output advected temperature [K].
        out_vapor_advected: Output advected vapor [kg kg-1].
        out_tke: Output turbulent kinetic energy [m2 s-2].
        out_precipitation: Output precipitation mixing ratio [kg kg-1].
        out_ice: Conditionally written output ice [kg kg-1].
        out_liquid: Conditionally written output liquid [kg kg-1].
        out_cloud_fraction: Conditionally written output cloud fraction.
    """
    from __externals__ import APPLY_SUB_MP, DTIME

    with computation(PARALLEL), interval(0, -1):
        out_height = height + topography
        out_pressure = pressure * 1.0e-2
        out_t = t
        out_vapor = vapor
        out_current_vapor = current_vapor
        out_density = 1.0e2 * out_pressure / (287.04 * t * (1.0 + 0.608 * vapor))
        out_tke = 1.0e-5
        out_precipitation = 0.0
        out_u = u
        out_v = v
        out_mass = mass
        out_omega = omega
        out_buoyancy = buoyancy
        out_t_advected = t + advective_t * DTIME
        out_vapor_advected = vapor + forcing_vapor * DTIME
        if APPLY_SUB_MP == 1:
            out_ice = ice
            out_liquid = liquid
            out_cloud_fraction = cloud_fraction


def _surface_scaling(
    pressure: FloatFieldIJ,
    topography: FloatFieldIJ,
    pbl_level: IntFieldIJ,
    t: FloatField,
    vapor: FloatField,
    height: FloatField,
    heat_flux: FloatFieldIJ,
    moisture_flux: FloatFieldIJ,
    out_pressure: FloatFieldIJ,
    out_topography: FloatFieldIJ,
    pbl_height: FloatFieldIJ,
    sensible_flux: FloatFieldIJ,
    latent_flux: FloatFieldIJ,
    velocity_scale: FloatFieldIJ,
    t_excess: FloatFieldIJ,
    vapor_excess: FloatFieldIJ,
    vapor_fix: FloatFieldIJ,
    last_error: IntFieldIJ,
) -> None:
    """Compute surface fluxes and boundary-layer trigger scales.

    Args:
        pressure: Input surface pressure [Pa].
        topography: Input surface height [m].
        pbl_level: Input zero-based boundary-layer index in bottom-to-top order.
        t: Input driver temperature [K], bottom to top.
        vapor: Input driver water vapor [kg kg-1], bottom to top.
        height: Input absolute layer height [m], bottom to top.
        heat_flux: Input kinematic heat flux [K m s-1].
        moisture_flux: Input surface moisture flux.
        out_pressure: Output surface pressure [hPa].
        out_topography: Output nonnegative surface height [m].
        pbl_height: Output boundary-layer height [m].
        sensible_flux: Output sensible heat flux [W m-2].
        latent_flux: Output latent heat flux [W m-2].
        velocity_scale: Output boundary-layer convective velocity scale [m s-1].
        t_excess: Output temperature excess [K].
        vapor_excess: Output water-vapor excess [kg kg-1].
        vapor_fix: Output vapor correction factor.
        last_error: Output previous-error sentinel.
    """
    from __externals__ import CP, TINY, XLV

    with computation(FORWARD), interval(0, 1):
        out_pressure = pressure * 1.0e-2
        out_topography = max(0.0, topography)
        pbl_height = height.at(K=pbl_level) - topography
        pten = t.at(K=0)
        pqen = vapor.at(K=0)
        paph = 100.0 * out_pressure
        density = paph / (287.04 * (pten * (1.0 + 0.608 * pqen)))
        sensible_flux = density * CP * heat_flux
        latent_flux = density * XLV * moisture_flux
        pahfs = -heat_flux * density * 1004.64
        pqhfl = -moisture_flux
        zkhvfl = (pahfs / 1004.64 + 0.608 * pten * pqhfl) / density
        pgeoh = 2.0 * (height.at(K=0) - topography) * MAPL_GRAV
        zws = max(0.0, 0.001 - 1.5 * 0.41 * zkhvfl * pgeoh / pten)
        t_excess = 0.0
        vapor_excess = 0.0
        if zws > TINY:
            zws = 1.2 * zws**0.3333
            t_excess = max(0.0, -1.5 * pahfs / (density * zws * 1004.64))
            vapor_excess = max(0.0, -1.5 * pqhfl / (density * zws))
        pgeoh = pbl_height * MAPL_GRAV
        zws = max(0.0, 0.001 - 1.5 * 0.41 * zkhvfl * pgeoh / pten)
        velocity_scale = 1.2 * zws**0.3333
        vapor_fix = 1.0
        last_error = -999


@dataclasses.dataclass
class PrePlumeLocals(LocalState):
    """Scratch used only while preparing plume inputs."""

    pbl_height: Local = dataclasses.field(
        metadata={
            "name": "pbl_height",
            "dims": [I_DIM, J_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    tke: Local = dataclasses.field(
        metadata={
            "name": "tke",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m2 s-2",
            "dtype": Float,
        }
    )
    precipitation_mixing_ratio: Local = dataclasses.field(
        metadata={
            "name": "precipitation_mixing_ratio",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )


class CumulusParameterizationPreprocessing(NDSLRuntime):
    """Prepare host and driver fields before the GF2020 plume loop."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: GF2020CumulusParameterizationConfig,
    ) -> None:
        """Allocate scratch and construct pre-plume stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate scratch.
            config: GF interface settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)
        self._locals = PrePlumeLocals.make_locals(quantity_factory)
        self._config = config
        self._scheme_config = scheme_config
        self._single_column = stencil_factory.grid_indexing.get_shape([I_DIM, J_DIM]) == (1, 1)

        # Construct stencils.
        self._surface_inputs = stencil_factory.from_dims_halo(
            func=_surface_inputs,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "SINGLE_COLUMN": self._single_column,
                "CONVECTION_TRACER": scheme_config.triggers.CONVECTION_TRACER,
            },
        )

        self._dynamics_geometry = stencil_factory.from_dims_halo(
            func=_dynamics_geometry,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._zero_surface_height = stencil_factory.from_dims_halo(
            func=_zero_surface_height,
            compute_dims=[I_DIM, J_DIM, K_INTERFACE_DIM],
        )

        self._environment = stencil_factory.from_dims_halo(
            func=_environment,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "DYNAMICS": config.GF_ENV_SETTING == 1,
                "CONVECTION_TRACER": scheme_config.triggers.CONVECTION_TRACER,
            },
        )

        self._surface_pressure = stencil_factory.from_dims_halo(
            func=_surface_pressure,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._set_value_2d = stencil_factory.from_dims_halo(
            func=set_value_2d,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._copy_2d = stencil_factory.from_dims_halo(
            func=copy_2d,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._zero_3d = stencil_factory.from_dims_halo(
            func=set_value,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._zero_interface = stencil_factory.from_dims_halo(
            func=set_value,
            compute_dims=[I_DIM, J_DIM, K_INTERFACE_DIM],
        )

        self._zero_integer = stencil_factory.from_dims_halo(
            func=_zero_integer,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._zero_integer_plumes = stencil_factory.from_dims_halo(
            func=_zero_integer_plumes,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._zero_real_plumes_2d = stencil_factory.from_dims_halo(
            func=_zero_real_plumes_2d,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._zero_real_plumes_3d = stencil_factory.from_dims_halo(
            func=_zero_real_plumes_3d,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._map_coordinates = stencil_factory.from_dims_halo(
            func=_map_coordinates,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._zero_chemistry = stencil_factory.from_dims_halo(
            func=_zero_chemistry,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"NUMBER_OF_TRACERS": int(config.NUMBER_OF_TRACERS)},
        )

        self._map_chemistry = stencil_factory.from_dims_halo(
            func=_map_chemistry,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "NUMBER_OF_TRACERS": int(config.NUMBER_OF_TRACERS),
                "MIN_TRACER": scheme_config.internal.MIN_TRACER,
            },
        )

        self._load_environment = stencil_factory.from_dims_halo(
            func=_load_environment,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "DTIME": config.DTIME,
                "APPLY_SUB_MP": scheme_config.triggers.APPLY_SUB_MP,
            },
        )

        self._surface_scaling = stencil_factory.from_dims_halo(
            func=_surface_scaling,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "CP": constants.CP,
                "TINY": Float(np.finfo(Float).tiny),
                "XLV": constants.XLV,
            },
        )

    def __call__(
        self,
        tendencies_vapor: Quantity,
        tendencies_t: Quantity,
        tendencies_u: Quantity,
        tendencies_v: Quantity,
        tendencies_liquid: Quantity,
        tendencies_ice: Quantity,
        tendencies_droplet_number: Quantity,
        tendencies_ice_number: Quantity,
        cloud_cloud_base_mass_flux: Quantity,
        cloud_precipitation_generated: Quantity,
        cloud_detrained_mass_flux: Quantity,
        cloud_condensate_source: Quantity,
        cloud_updraft_fraction: Quantity,
        cloud_omega_updraft: Quantity,
        cloud_condensate: Quantity,
        plume_entrainment_parameter: Quantity,
        plume_updraft_mass_flux_deep: Quantity,
        plume_updraft_mass_flux_mid: Quantity,
        plume_updraft_mass_flux_shallow: Quantity,
        plume_downdraft_mass_flux_deep: Quantity,
        gf_evaporation_sublimation: Local,
        cloud_total_water_flux: Quantity,
        cloud_updraft_mass_flux: Quantity,
        gf_precipitation_flux: Local,
        precipitation_surface_rate: Quantity,
        closure_lightning_density: Quantity,
        plume_sigma_deep: Quantity,
        plume_sigma_mid: Quantity,
        plume_cloud_base_mass_flux_deep: Quantity,
        plume_cloud_base_mass_flux_mid: Quantity,
        plume_cloud_base_mass_flux_shallow: Quantity,
        plume_convection_code_deep: Quantity,
        plume_convection_code_mid: Quantity,
        plume_convection_code_shallow: Quantity,
        closure_work_function_0: Quantity,
        closure_work_function_1: Quantity,
        closure_work_function_2: Quantity,
        closure_work_function_3: Quantity,
        closure_work_function_boundary_layer: Quantity,
        closure_work_function_inhibition: Quantity,
        closure_timescale_boundary_layer: Quantity,
        closure_timescale_deep: Quantity,
        closure_timescale_mid: Quantity,
        surface_t_2m: Quantity,
        t_2m_max: Float,
        boundary_layer_boundary_layer_level_for_uw_shallow_conv: Quantity,  # Optional in host state.
        surface_sensible_heat_flux: Quantity,  # Optional in host state.
        atmos_scalar_diffusivity_interface: Quantity,  # Optional in host state.
        atmos_t: Quantity,
        mixing_ratio_vapor: Quantity,
        atmos_p_interface: Quantity,
        surface_land_fraction: Quantity,
        gf_adjusted_area: Local,
        surface_evaporation: Quantity,
        surface_surface_geopotential_height: Quantity,
        closure_precipitable_water: Quantity,
        closure_saturation_precipitable_water: Quantity,
        dynamics_input_p_interface: Quantity,
        dynamics_input_t: Quantity,
        dynamics_input_vapor: Quantity,
        dynamics_input_u: Quantity,
        dynamics_input_v: Quantity,
        gf_p: Local,
        atmos_u: Quantity,
        atmos_v: Quantity,
        gf_layer_height_above_surface: Local,
        gf_edge_height_above_surface: Local,
        gf_mass: Local,
        atmos_omega: Quantity,
        concentration_liquid: Quantity,
        mixing_ratio_large_scale_liquid: Quantity,
        mixing_ratio_convective_liquid: Quantity,
        mixing_ratio_large_scale_ice: Quantity,
        mixing_ratio_convective_ice: Quantity,
        cloud_fraction_large_scale: Quantity,
        cloud_fraction_convective: Quantity,
        gf_convection_tracer: Quantity,
        plume_w_subgrid_deep: Quantity,
        plume_w_subgrid_mid: Quantity,
        plume_w_subgrid_shallow: Quantity,
        forcing_dt_dt_dynamics: Quantity,
        forcing_vapor_dynamics: Quantity,
        forcing_dt_dt_shortwave: Quantity,
        forcing_dt_dt_longwave: Quantity,
        forcing_dt_dt_boundary_layer: Quantity,
        forcing_vapor_boundary_layer: Quantity,
        grid_data_longitude: Quantity,
        grid_data_latitude: Quantity,
        grid_data_convection_fraction: Quantity,
        grid_data_surface_type: Quantity,
        gf_stochastic_multiplier: Local,
        local: CumulusParameterizationLocals,
        tracer_locals: CumulusParameterizationTracerLocals,
        chemistry_tracers: Quantity,
    ) -> None:
        """Prepare fields and set the single-column stop flag.

        Field units and dimensions follow their host-state and GF workspace definitions.

        Args:
            tendencies_vapor: Output tendencies vapor [kg kg-1 s-1]; axes: i, j, k.
            tendencies_t: Output tendencies t [K s-1]; axes: i, j, k.
            tendencies_u: Output tendencies u [m s-2]; axes: i, j, k.
            tendencies_v: Output tendencies v [m s-2]; axes: i, j, k.
            tendencies_liquid: Output tendencies liquid [kg kg-1 s-1]; axes: i, j, k.
            tendencies_ice: Output tendencies ice [kg kg-1 s-1]; axes: i, j, k.
            tendencies_droplet_number: Output tendencies droplet number [m-3 s-1]; axes: i, j, k.
            tendencies_ice_number: Output tendencies ice number [m-3 s-1]; axes: i, j, k.
            cloud_cloud_base_mass_flux: Output cloud cloud base mass flux [kg m-2 s-1]; axes: i, j, k.
            cloud_precipitation_generated: Output cloud precipitation generated [kg kg-1]; axes: i, j, k.
            cloud_detrained_mass_flux: Output cloud detrained mass flux [kg m-2 s-1]; axes: i, j, k.
            cloud_condensate_source: Output cloud condensate source [kg m-2 s-1]; axes: i, j, k.
            cloud_updraft_fraction: Output cloud updraft fraction [1]; axes: i, j, k.
            cloud_omega_updraft: Output cloud omega updraft [hPa s-1]; axes: i, j, k.
            cloud_condensate: Output cloud condensate [kg kg-1]; axes: i, j, k.
            plume_entrainment_parameter: Output plume entrainment parameter [m-1]; axes: i, j, k.
            plume_updraft_mass_flux_deep: Output plume updraft mass flux deep [kg m-2 s-1]; axes: i, j, k.
            plume_updraft_mass_flux_mid: Output plume updraft mass flux mid [kg m-2 s-1]; axes: i, j, k.
            plume_updraft_mass_flux_shallow: Output plume updraft mass flux shallow [kg m-2 s-1]; axes: i, j,
                k.
            plume_downdraft_mass_flux_deep: Output plume downdraft mass flux deep [kg m-2 s-1]; axes: i, j, k.
            gf_evaporation_sublimation: Output gf evaporation sublimation [kg kg-1 s-1]; axes: i, j, k.
            cloud_total_water_flux: Output cloud total water flux [kg kg-1 m s-1]; axes: i, j, k_interface.
            cloud_updraft_mass_flux: Output cloud updraft mass flux [kg m-2 s-1]; axes: i, j, k_interface.
            gf_precipitation_flux: Output gf precipitation flux [kg m-2 s-1]; axes: i, j, k_interface.
            precipitation_surface_rate: Output precipitation surface rate [kg m-2 s-1]; axes: i, j.
            closure_lightning_density: Output closure lightning density [km-2 day-1]; axes: i, j.
            plume_sigma_deep: Output plume sigma deep [1]; axes: i, j.
            plume_sigma_mid: Output plume sigma mid [1]; axes: i, j.
            plume_cloud_base_mass_flux_deep: Output plume cloud base mass flux deep [kg m-2 s-1]; axes: i, j.
            plume_cloud_base_mass_flux_mid: Output plume cloud base mass flux mid [kg m-2 s-1]; axes: i, j.
            plume_cloud_base_mass_flux_shallow: Output plume cloud base mass flux shallow [kg m-2 s-1]; axes:
                i, j.
            plume_convection_code_deep: Output plume convection code deep [1]; axes: i, j.
            plume_convection_code_mid: Output plume convection code mid [1]; axes: i, j.
            plume_convection_code_shallow: Output plume convection code shallow [1]; axes: i, j.
            closure_work_function_0: Output closure work function 0 [J kg-1]; axes: i, j.
            closure_work_function_1: Output closure work function 1 [J kg-1]; axes: i, j.
            closure_work_function_2: Output closure work function 2 [J kg-1]; axes: i, j.
            closure_work_function_3: Output closure work function 3 [J kg-1]; axes: i, j.
            closure_work_function_boundary_layer: Output closure work function boundary layer [J kg-1 s-1];
                axes: i, j.
            closure_work_function_inhibition: Output closure work function inhibition [J kg-1]; axes: i, j.
            closure_timescale_boundary_layer: Output closure timescale boundary layer [s]; axes: i, j.
            closure_timescale_deep: Output closure timescale deep [s]; axes: i, j.
            closure_timescale_mid: Output closure timescale mid [s]; axes: i, j.
            surface_t_2m: Input surface t 2m [K]; axes: i, j.
            t_2m_max: Maximum two-meter temperature over the domain [K].
            boundary_layer_boundary_layer_level_for_uw_shallow_conv: Input boundary layer boundary layer level
                for uw shallow conv [1]; axes: i, j.
            surface_sensible_heat_flux: Input surface sensible heat flux [W m-2]; axes: i, j.
            atmos_scalar_diffusivity_interface: Input atmos scalar diffusivity interface [m2 s-1]; axes: i, j,
                k_interface.
            atmos_t: Input atmos t [K]; axes: i, j, k.
            mixing_ratio_vapor: Input mixing ratio vapor [kg kg-1]; axes: i, j, k.
            atmos_p_interface: Input atmos p interface [Pa]; axes: i, j, k_interface.
            surface_land_fraction: Input surface land fraction [1]; axes: i, j.
            gf_adjusted_area: Input gf adjusted area [m2]; axes: i, j.
            surface_evaporation: Input surface evaporation [kg kg-1 s-1]; axes: i, j.
            surface_surface_geopotential_height: Input surface surface geopotential height [m2 s-2]; axes: i,
                j.
            closure_precipitable_water: Input closure precipitable water [kg m-2]; axes: i, j.
            closure_saturation_precipitable_water: Input closure saturation precipitable water [kg m-2]; axes:
                i, j.
            dynamics_input_p_interface: Input dynamics input p interface [Pa]; axes: i, j, k_interface.
            dynamics_input_t: Input dynamics input t [K]; axes: i, j, k.
            dynamics_input_vapor: Input dynamics input vapor [kg kg-1]; axes: i, j, k.
            dynamics_input_u: Input dynamics input u [m s-1]; axes: i, j, k.
            dynamics_input_v: Input dynamics input v [m s-1]; axes: i, j, k.
            gf_p: Input gf p [Pa]; axes: i, j, k.
            atmos_u: Input atmos u [m s-1]; axes: i, j, k.
            atmos_v: Input atmos v [m s-1]; axes: i, j, k.
            gf_layer_height_above_surface: Input gf layer height above surface [m]; axes: i, j, k.
            gf_edge_height_above_surface: Input gf edge height above surface [m]; axes: i, j, k_interface.
            gf_mass: Input gf mass [kg m-2]; axes: i, j, k.
            atmos_omega: Input atmos omega [Pa s-1]; axes: i, j, k.
            concentration_liquid: Input concentration liquid [m-3]; axes: i, j, k.
            mixing_ratio_large_scale_liquid: Input mixing ratio large scale liquid [kg kg-1]; axes: i, j, k.
            mixing_ratio_convective_liquid: Input mixing ratio convective liquid [kg kg-1]; axes: i, j, k.
            mixing_ratio_large_scale_ice: Input mixing ratio large scale ice [kg kg-1]; axes: i, j, k.
            mixing_ratio_convective_ice: Input mixing ratio convective ice [kg kg-1]; axes: i, j, k.
            cloud_fraction_large_scale: Input cloud fraction large scale [1]; axes: i, j, k.
            cloud_fraction_convective: Input cloud fraction convective [1]; axes: i, j, k.
            gf_convection_tracer: Input gf convection tracer [1]; axes: i, j, k.
            plume_w_subgrid_deep: Input plume w subgrid deep [m s-1]; axes: i, j, k.
            plume_w_subgrid_mid: Input plume w subgrid mid [m s-1]; axes: i, j, k.
            plume_w_subgrid_shallow: Input plume w subgrid shallow [m s-1]; axes: i, j, k.
            forcing_dt_dt_dynamics: Input forcing dt dt dynamics [K s-1]; axes: i, j, k.
            forcing_vapor_dynamics: Input forcing vapor dynamics [kg kg-1 s-1]; axes: i, j, k.
            forcing_dt_dt_shortwave: Input forcing dt dt shortwave [K s-1]; axes: i, j, k.
            forcing_dt_dt_longwave: Input forcing dt dt longwave [K s-1]; axes: i, j, k.
            forcing_dt_dt_boundary_layer: Input forcing dt dt boundary layer [K s-1]; axes: i, j, k.
            forcing_vapor_boundary_layer: Input forcing vapor boundary layer [kg kg-1 s-1]; axes: i, j, k.
            grid_data_longitude: Input grid data longitude [radians]; axes: i, j.
            grid_data_latitude: Input grid data latitude [radians]; axes: i, j.
            grid_data_convection_fraction: Input grid data convection fraction [1]; axes: i, j.
            grid_data_surface_type: Input grid data surface type [1]; axes: i, j.
            gf_stochastic_multiplier: Input gf stochastic multiplier [1]; axes: i, j.
            local: Shared input and output workspace.
            tracer_locals: Shared tracer workspace.
            chemistry_tracers: Host tracer mixing ratios, required for nonzero tracer
                transport; axes: i, j, k, species.
        """
        # Initialization

        # Zero out standard outputs.
        for target_field in (
            tendencies_vapor,
            tendencies_t,
            tendencies_u,
            tendencies_v,
            tendencies_liquid,
            tendencies_ice,
            tendencies_droplet_number,
            tendencies_ice_number,
            cloud_cloud_base_mass_flux,
            cloud_precipitation_generated,
            cloud_detrained_mass_flux,
            cloud_condensate_source,
            cloud_updraft_fraction,
            cloud_omega_updraft,
            cloud_condensate,
            plume_entrainment_parameter,
            plume_updraft_mass_flux_deep,
            plume_updraft_mass_flux_mid,
            plume_updraft_mass_flux_shallow,
            plume_downdraft_mass_flux_deep,
            gf_evaporation_sublimation,
        ):
            self._zero_3d(field=target_field, value=Float(0.0))

        for target_field in (
            cloud_total_water_flux,
            cloud_updraft_mass_flux,
            gf_precipitation_flux,
        ):
            self._zero_interface(field=target_field, value=Float(0.0))

        for target_field in (
            precipitation_surface_rate,
            closure_lightning_density,
            plume_sigma_deep,
            plume_sigma_mid,
            plume_cloud_base_mass_flux_deep,
            plume_cloud_base_mass_flux_mid,
            plume_cloud_base_mass_flux_shallow,
            plume_convection_code_deep,
            plume_convection_code_mid,
            plume_convection_code_shallow,
            closure_work_function_0,
            closure_work_function_1,
            closure_work_function_2,
            closure_work_function_3,
            closure_work_function_boundary_layer,
            closure_work_function_inhibition,
            closure_timescale_boundary_layer,
            closure_timescale_deep,
            closure_timescale_mid,
        ):
            self._set_value_2d(field=target_field, value=Float(0.0))

        # Zero out internal tracking arrays.
        self._zero_integer(field=local.do_this_column)
        for target_field in (
            local.error_code,
            local.updraft_origin_level,
            local.lcl_level,
            local.downdraft_origin_level,
            local.cloud_base_level,
            local.cloud_top_level,
            local.stable_level,
            local.stable_level_mid,
        ):
            self._zero_integer_plumes(field=target_field)

        for target_field in (
            local.cloud_base_mass_flux,
            local.precipitation,
            local.downdraft_efficiency,
            local.integrated_condensate,
            local.scale_dependence,
        ):
            self._zero_real_plumes_2d(field=target_field)

        for target_field in (
            local.cloud_pressure,
            local.entrainment,
            local.updraft_entrainment,
            local.updraft_detrainment,
            local.downdraft_entrainment,
            local.downdraft_detrainment,
            local.updraft_mass_flux,
            local.downdraft_mass_flux,
            local.updraft_precipitation,
            local.downdraft_precipitation,
            local.updraft_liquid,
            local.updraft_t,
            local.convective_cloud_fraction,
        ):
            self._zero_real_plumes_3d(field=target_field)

        # Initialize the local plume tendency arrays.
        for target_field in (
            local.plume_t_tendency,
            local.plume_vapor_tendency,
            local.plume_condensate_tendency,
            local.plume_u_tendency,
            local.plume_v_tendency,
            local.plume_buoyancy_tendency,
            local.plume_liquid_number_tendency,
            local.plume_ice_number_tendency,
            local.plume_liquid_tendency,
            local.plume_ice_tendency,
        ):
            self._zero_real_plumes_3d(field=target_field)

        # Initialize subsidence microphysics arrays when enabled.
        if self._scheme_config.triggers.APPLY_SUB_MP == 1:
            for target_field in (
                local.plume_subsidence_ice,
                local.plume_subsidence_liquid,
                local.plume_subsidence_cloud_fraction,
            ):
                self._zero_real_plumes_3d(field=target_field)

        # Zero aggregated feedback tendencies and precipitation fields.
        for target_field in (
            local.source_t,
            local.source_vapor,
            local.source_condensate,
            local.source_u,
            local.source_v,
            local.source_buoyancy,
            local.source_liquid_number,
            local.source_ice_number,
            local.source_liquid,
            local.source_ice,
            local.subsidence_ice,
            local.subsidence_liquid,
            local.subsidence_cloud_fraction,
            local.evaporation_sublimation,
            local.precipitation_flux,
        ):
            self._zero_3d(field=target_field, value=Float(0.0))

        self._set_value_2d(field=local.precipitation_rate, value=Float(0.0))

        for target_field in (
            local.lightning_density,
            local.work_function_0,
            local.work_function_1,
            local.work_function_2,
            local.work_function_3,
            local.work_function_boundary_layer,
            local.work_function_inhibition,
            local.timescale_boundary_layer,
            local.timescale_deep,
            local.timescale_mid,
        ):
            self._set_value_2d(field=target_field, value=Float(0.0))

        # SCM exit check: leave the initialized outputs in place if two-meter
        # temperature is unavailable for a single-column domain.
        if not (self._single_column and t_2m_max < 1.0e-6):
            # GEOS to GF data mapping

            # Map 2D surface inputs and the PBL index. Use the lowest-layer
            # temperature if two-meter temperature is unavailable; initialize
            # column saturation when the convection tracer is enabled.
            # An unset PBL index maps to the bottom level without a flipped-index access.
            self._surface_inputs(
                t=atmos_t,
                vapor=mixing_ratio_vapor,
                p_interface=atmos_p_interface,
                t_2m=surface_t_2m,
                land_fraction=surface_land_fraction,
                area=gf_adjusted_area,
                evaporation=surface_evaporation,
                sensible_heat_flux=surface_sensible_heat_flux,
                surface_geopotential=surface_surface_geopotential_height,
                pbl_level_host=boundary_layer_boundary_layer_level_for_uw_shallow_conv,
                precipitable_water=closure_precipitable_water,
                saturation_precipitable_water=closure_saturation_precipitable_water,
                t_2m_max=t_2m_max,
                aerosol_optical_thickness=local.aerosol_optical_thickness,
                surface_t=local.surface_t,
                surface_moisture_flux=local.surface_moisture_flux,
                surface_heat_flux=local.surface_heat_flux,
                topography=local.topography,
                ocean_fraction=local.ocean_fraction,
                grid_length=local.grid_length,
                pbl_level=local.pbl_level,
                column_saturation=local.column_saturation,
            )

            # Environmental state settings (current vs. dynamics forcing).
            # Reconstruct pressure, mass, and heights for the dynamics state.
            if self._config.GF_ENV_SETTING == 1:
                self._zero_surface_height(edge_height=local.dynamics_edge_height)
                self._dynamics_geometry(
                    p_interface=dynamics_input_p_interface,
                    t=dynamics_input_t,
                    vapor=dynamics_input_vapor,
                    p=local.dynamics_p,
                    mass=local.dynamics_mass,
                    layer_height=local.dynamics_layer_height,
                    edge_height=local.dynamics_edge_height,
                )
                t = dynamics_input_t
                p = local.dynamics_p
                vapor = dynamics_input_vapor
                u = dynamics_input_u
                v = dynamics_input_v
                p_interface = dynamics_input_p_interface
                layer_height = local.dynamics_layer_height
                edge_height = local.dynamics_edge_height
                mass = local.dynamics_mass
            else:
                t = atmos_t
                p = gf_p
                vapor = mixing_ratio_vapor
                u = atmos_u
                v = atmos_v
                p_interface = atmos_p_interface
                layer_height = gf_layer_height_above_surface
                edge_height = gf_edge_height_above_surface
                mass = gf_mass

            # Set up 3D arrays, including liquid CCN via cbf, and reverse the host
            # vertical order. Transfer sub-grid vertical velocity and initialize
            # the convection tracer (cold pool memory).
            self._surface_pressure(p_interface=p_interface, surface_pressure=local.surface_pressure)
            self._environment(
                t=t,
                p=p,
                vapor=vapor,
                u=u,
                v=v,
                omega=atmos_omega,
                layer_height=layer_height,
                edge_height=edge_height,
                mass=mass,
                diffusivity=atmos_scalar_diffusivity_interface,
                current_vapor=mixing_ratio_vapor,
                activated_liquid=concentration_liquid,
                large_scale_liquid=mixing_ratio_large_scale_liquid,
                convective_liquid=mixing_ratio_convective_liquid,
                large_scale_ice=mixing_ratio_large_scale_ice,
                convective_ice=mixing_ratio_convective_ice,
                large_scale_cloud_fraction=cloud_fraction_large_scale,
                convective_cloud_fraction=cloud_fraction_convective,
                convection_tracer=gf_convection_tracer,
                w_deep=plume_w_subgrid_deep,
                w_mid=plume_w_subgrid_mid,
                w_shallow=plume_w_subgrid_shallow,
                dt_dt_dynamics=forcing_dt_dt_dynamics,
                vapor_dynamics=forcing_vapor_dynamics,
                dt_dt_shortwave=forcing_dt_dt_shortwave,
                dt_dt_longwave=forcing_dt_dt_longwave,
                dt_dt_boundary_layer=forcing_dt_dt_boundary_layer,
                vapor_boundary_layer=forcing_vapor_boundary_layer,
                out_t=local.t,
                out_p=local.p,
                out_vapor=local.vapor,
                out_current_vapor=local.current_vapor,
                out_u=local.u,
                out_v=local.v,
                out_omega=local.omega,
                out_layer_height=local.layer_height,
                out_edge_height=local.edge_height,
                out_mass=local.mass,
                out_diffusivity=local.diffusivity,
                ccn=local.ccn,
                liquid=local.liquid,
                ice=local.ice,
                cloud_fraction=local.cloud_fraction,
                buoyancy_excess=local.buoyancy_excess,
                out_w_deep=local.w_subgrid_deep,
                out_w_mid=local.w_subgrid_mid,
                out_w_shallow=local.w_subgrid_shallow,
                grid_forcing_t=local.grid_forcing_t,
                grid_forcing_vapor=local.grid_forcing_vapor,
                advective_forcing_t=local.advective_forcing_t,
                subgrid_forcing_t=local.subgrid_forcing_t,
                subgrid_forcing_vapor=local.subgrid_forcing_vapor,
                dz=local.dz,
                air_density=local.air_density,
            )

            # Surface / map projections: convert longitude and latitude to degrees.
            self._map_coordinates(
                longitude=grid_data_longitude,
                latitude=grid_data_latitude,
                out_longitude=local.plume_surface.longitude,
                out_latitude=local.plume_surface.latitude,
            )
            self._copy_2d(input=grid_data_convection_fraction, output=local.convection_fraction)
            self._copy_2d(input=grid_data_surface_type, output=local.surface_type)
            self._copy_2d(input=gf_stochastic_multiplier, output=local.stochastic_multiplier)

            # GF2020 driver setup: initialize local slices, load vertical profiles,
            # and compute boundary-layer scaling and surface forcing.
            # The moisture advection trigger (ADV_TRIGGER == 2) is not implemented.
            # Initialize local slice arrays.
            for target_field in (
                local.plume_environment.omega,
                local.feedback.vapor_tendency,
                local.plume_environment.temperature_perturbation,
            ):
                self._zero_3d(field=target_field, value=Float(0.0))

            # Vertical array loading, including resolved microphysics when enabled.
            self._load_environment(
                t=local.t,
                vapor=local.vapor,
                current_vapor=local.current_vapor,
                pressure=local.p,
                height=local.layer_height,
                topography=local.topography,
                u=local.u,
                v=local.v,
                mass=local.mass,
                omega=local.omega,
                buoyancy=local.buoyancy_excess,
                advective_t=local.advective_forcing_t,
                forcing_vapor=local.grid_forcing_vapor,
                ice=local.ice,
                liquid=local.liquid,
                cloud_fraction=local.cloud_fraction,
                out_t=local.plume_environment.t,
                out_vapor=local.plume_environment.vapor,
                out_current_vapor=local.plume_environment.current_vapor,
                out_pressure=local.plume_environment.pressure,
                out_height=local.plume_environment.height,
                out_density=local.plume_environment.density,
                out_u=local.plume_environment.u,
                out_v=local.plume_environment.v,
                out_mass=local.plume_environment.mass,
                out_omega=local.plume_environment.omega,
                out_buoyancy=local.plume_environment.buoyancy,
                out_t_advected=local.plume_environment.t_advected,
                out_vapor_advected=local.plume_environment.vapor_advected,
                out_tke=self._locals.tke,
                out_precipitation=self._locals.precipitation_mixing_ratio,
                out_ice=local.plume_environment.ice,
                out_liquid=local.plume_environment.liquid,
                out_cloud_fraction=local.plume_environment.cloud_fraction,
            )

            # Boundary layer scaling and surface forcing. Recompute the velocity
            # scale for shallow closure (Grant 2001) over the true PBL depth.
            self._surface_scaling(
                pressure=local.surface_pressure,
                topography=local.topography,
                pbl_level=local.pbl_level,
                t=local.plume_environment.t,
                vapor=local.plume_environment.vapor,
                height=local.plume_environment.height,
                heat_flux=local.surface_heat_flux,
                moisture_flux=local.surface_moisture_flux,
                out_pressure=local.plume_surface.pressure,
                out_topography=local.plume_surface.topography,
                pbl_height=self._locals.pbl_height,
                sensible_flux=local.plume_surface.sensible_heat_flux,
                latent_flux=local.plume_surface.latent_heat_flux,
                velocity_scale=local.plume_surface.velocity_scale,
                t_excess=local.plume_surface.t_excess,
                vapor_excess=local.plume_surface.vapor_excess,
                vapor_fix=local.feedback.vapor_fix,
                last_error=local.plume_surface.last_error,
            )

            # Initialize tracer feedback and, when transport is enabled, load
            # host tracers in GF vertical order with the minimum tracer bound.
            self._zero_chemistry(field=tracer_locals.source)
            if self._config.USE_TRACER_TRANSP == 1:
                for target_field in (
                    tracer_locals.tendency_shallow,
                    tracer_locals.tendency_mid,
                    tracer_locals.tendency_deep,
                ):
                    self._zero_chemistry(field=target_field)
                self._map_chemistry(
                    tracers=chemistry_tracers,
                    chemistry=tracer_locals.chemistry,
                )
