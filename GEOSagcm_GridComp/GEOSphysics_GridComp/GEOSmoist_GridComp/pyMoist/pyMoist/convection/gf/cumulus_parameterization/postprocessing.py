from typing import cast

from ndsl import Local, NDSLRuntime, Quantity, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, K, PARALLEL, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ
from ndsl.stencils.basic_operations import set_value
from ndsl.stencils.basic_operations_2d import copy_2d

from pyMoist.constants import MAPL_UNDEF
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization.config import (
    CumulusParameterizationConfig,
)
from pyMoist.convection.gf.cumulus_parameterization.locals import (
    CumulusParameterizationLocals,
    CumulusParameterizationTracerLocals,
)
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import (
    FloatFieldIJPlume,
    FloatFieldPlume,
    IntFieldIJPlume,
)
from pyMoist.convection_tracers import FloatField_ConvectionTracers
from pyMoist.saturation_tables import (
    GlobalTable_saturation_tables,
    get_saturation_vapor_pressure_table,
    saturation_specific_humidity_liquid_surface,
)


def _select_columns(error_code: IntFieldIJPlume, do_this_column: IntFieldIJ) -> None:
    """Mark disabled plumes and select columns with at least one successful plume.

    Args:
        error_code: Input/output plume error codes in deep, shallow, mid order.
        do_this_column: Output active-column flag.
    """
    from __externals__ import DEEP, MID, SHALLOW

    with computation(FORWARD), interval(0, 1):
        if DEEP == 0:
            error_code[0, 0][0] = -99
        if SHALLOW == 0:
            error_code[0, 0][1] = -99
        if MID == 0:
            error_code[0, 0][2] = -99
        do_this_column = 0
        if (
            error_code[0, 0][0] == 0
            or error_code[0, 0][1] == 0
            or error_code[0, 0][2] == 0
        ):
            do_this_column = 1


def _aggregate_tendency(
    plume_tendency: FloatFieldPlume,
    vapor_fix: FloatFieldIJ,
    do_this_column: IntFieldIJ,
    source: FloatField,
) -> None:
    """Aggregate a thermodynamic or momentum tendency in Fortran's order.

    Args:
        plume_tendency: Input bottom-to-top profiles with a deep, shallow, mid plume dimension.
        vapor_fix: Input column moisture scaling factor.
        do_this_column: Input active-column flag.
        source: Output bottom-to-top aggregated tendency in active columns.
    """
    from __externals__ import MOMENTUM

    with computation(PARALLEL), interval(...):
        if do_this_column == 1:
            if MOMENTUM:
                source = (
                    plume_tendency[0, 0, 0][0]
                    + plume_tendency[0, 0, 0][2]
                    + plume_tendency[0, 0, 0][1]
                ) * vapor_fix
            else:
                source = (
                    plume_tendency[0, 0, 0][1]
                    + plume_tendency[0, 0, 0][0]
                    + plume_tendency[0, 0, 0][2]
                ) * vapor_fix


def _aggregate_chemistry(
    deep: FloatField_ConvectionTracers,
    mid: FloatField_ConvectionTracers,
    shallow: FloatField_ConvectionTracers,
    vapor_fix: FloatFieldIJ,
    do_this_column: IntFieldIJ,
    source: FloatField_ConvectionTracers,
) -> None:
    """Aggregate bottom-to-top chemistry tendencies in active columns.

    Args:
        deep: Input deep-plume tendencies for each chemistry species.
        mid: Input mid-plume tendencies for each chemistry species.
        shallow: Input shallow-plume tendencies for each chemistry species.
        vapor_fix: Input column moisture scaling factor.
        do_this_column: Input active-column flag.
        source: Output aggregated species tendencies.
    """
    from __externals__ import NUMBER_OF_TRACERS

    with computation(PARALLEL), interval(...):
        if do_this_column == 1:
            species = 0
            while species < NUMBER_OF_TRACERS:
                source[0, 0, 0][species] = (
                    deep[0, 0, 0][species]
                    + mid[0, 0, 0][species]
                    + shallow[0, 0, 0][species]
                ) * vapor_fix
                species = species + 1


def _feedback_chemistry(
    source: FloatField_ConvectionTracers,
    do_this_column: IntFieldIJ,
    tracers: FloatField_ConvectionTracers,
) -> None:
    """Apply chemistry tendencies to host-order tracers in active columns.

    Args:
        source: Input bottom-to-top species tendencies.
        do_this_column: Input active-column flag.
        tracers: Input/output host-order species mixing ratios.
    """
    from __externals__ import DTIME, MIN_TRACER, NUMBER_OF_TRACERS, k_end

    with computation(PARALLEL), interval(...):
        if do_this_column == 1:
            species = 0
            while species < NUMBER_OF_TRACERS:
                value = tracers[0, 0, 0][species] + DTIME * source.at(
                    K=k_end - K, ddim=[species]
                )
                tracers[0, 0, 0][species] = max(value, MIN_TRACER)
                species = species + 1


def _feedback_precipitation(
    do_this_column: IntFieldIJ,
    precipitation_rate: FloatFieldIJ,
    evaporation_sublimation: FloatField,
    precipitation_flux: FloatField,
    surface_rate: FloatFieldIJ,
    host_evaporation_sublimation: FloatField,
    host_precipitation_flux: FloatField,
) -> None:
    """Copy active-column precipitation and evaporation to host orientation.

    Args:
        do_this_column: Input active-column flag.
        precipitation_rate: Input accumulated surface precipitation rate.
        evaporation_sublimation: Input bottom-to-top evaporation and sublimation.
        precipitation_flux: Input bottom-to-top precipitation flux.
        surface_rate: Output surface precipitation rate in active columns.
        host_evaporation_sublimation: Output host-order evaporation and sublimation.
        host_precipitation_flux: Output host interface flux at interfaces 1 through nz.
    """
    from __externals__ import k_end

    with computation(FORWARD), interval(0, 1):
        if do_this_column == 1:
            surface_rate = precipitation_rate
    with computation(FORWARD), interval(...):
        if do_this_column == 1:
            host_evaporation_sublimation = evaporation_sublimation.at(K=k_end - K)
            host_precipitation_flux[0, 0, 1] = precipitation_flux.at(K=k_end - K)


def _extract_tendency(source: FloatField, tendency: FloatField) -> None:
    """Reverse a driver source into its host-order tendency.

    Args:
        source: Input bottom-to-top source profile.
        tendency: Output top-to-bottom host tendency.
    """
    from __externals__ import k_end

    with computation(PARALLEL), interval(...):
        tendency = source.at(K=k_end - K)


def _precipitation_work_functions(
    precipitation: FloatFieldIJPlume,
    vapor_fix: FloatFieldIJ,
    work_function_2: FloatFieldIJ,
    work_function_3: FloatFieldIJ,
) -> None:
    """Extract mid and deep precipitation diagnostics for every column.

    Args:
        precipitation: Input plume precipitation in deep, shallow, mid order.
        vapor_fix: Input column moisture scaling factor.
        work_function_2: Output mid-plume precipitation diagnostic.
        work_function_3: Output deep-plume precipitation diagnostic.
    """
    with computation(FORWARD), interval(0, 1):
        work_function_2 = precipitation[0, 0][2] * vapor_fix
        work_function_3 = precipitation[0, 0][0] * vapor_fix


def _plume_column_diagnostics(
    plume: Int,
    enabled: Int,
    error_code: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    pressure: FloatField,
    base_mass_flux: FloatFieldIJPlume,
    sigma: FloatFieldIJPlume,
    host_top_pressure: FloatFieldIJ,
    host_base_mass_flux: FloatFieldIJ,
    host_sigma: FloatFieldIJ,
    host_code: FloatFieldIJ,
) -> None:
    """Extract one plume's column diagnostics.

    Args:
        plume: Plume index in deep, shallow, mid order.
        enabled: Whether this plume is enabled.
        error_code: Input plume error codes.
        cloud_top: Input zero-based bottom-to-top cloud-top indices.
        pressure: Input bottom-to-top pressure [Pa].
        base_mass_flux: Input plume base mass flux [kg m-2 s-1].
        sigma: Input plume scale-dependent factor.
        host_top_pressure: Output cloud-top pressure [Pa], or MAPL_UNDEF.
        host_base_mass_flux: Output cloud-base mass flux for successful plumes.
        host_sigma: Output deep or mid scale-dependent factor.
        host_code: Output converted convection code when any plume is enabled.
    """
    from __externals__ import HAS_PLUMES

    with computation(FORWARD), interval(0, 1):
        host_top_pressure = MAPL_UNDEF
        if enabled == 1 and error_code[0, 0][plume] == 0:
            host_top_pressure = pressure.at(K=cloud_top[0, 0][plume])
            host_base_mass_flux = base_mass_flux[0, 0][plume]
            if plume != 1:
                host_sigma = sigma[0, 0][plume]
        if HAS_PLUMES:
            code = error_code[0, 0][plume]
            if code == 0:
                code = 1
            elif code > 1:
                code = 0
            host_code = 1.0 * code


def _extract_plume_profiles(
    plume: Int,
    error_code: IntFieldIJPlume,
    base_mass_flux: FloatFieldIJPlume,
    downdraft_efficiency: FloatFieldIJPlume,
    updraft_mass_flux: FloatFieldPlume,
    downdraft_mass_flux: FloatFieldPlume,
    host_updraft_profile: FloatField,
    host_downdraft_profile: FloatField,
) -> None:
    """Extract host-order mass-flux profiles for one successful plume.

    Args:
        plume: Plume index in deep, shallow, mid order.
        error_code: Input plume error codes.
        base_mass_flux: Input plume cloud-base mass flux [kg m-2 s-1].
        downdraft_efficiency: Input plume downdraft efficiency.
        updraft_mass_flux: Input bottom-to-top normalized updraft mass flux.
        downdraft_mass_flux: Input bottom-to-top normalized downdraft mass flux.
        host_updraft_profile: Output host-order plume updraft mass flux.
        host_downdraft_profile: Output host-order deep-plume downdraft mass flux.
    """
    from __externals__ import k_end

    with computation(PARALLEL), interval(...):
        if error_code[0, 0][plume] == 0:
            xmb = base_mass_flux[0, 0][plume]
            host_updraft_profile = updraft_mass_flux.at(K=k_end - K, ddim=[plume]) * xmb
            if plume == 0:
                host_downdraft_profile = (
                    downdraft_mass_flux.at(K=k_end - K, ddim=[plume])
                    * downdraft_efficiency[0, 0][plume]
                    * xmb
                )


def _plume_profiles(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    base_mass_flux: FloatFieldIJPlume,
    downdraft_efficiency: FloatFieldIJPlume,
    updraft_mass_flux: FloatFieldPlume,
    downdraft_mass_flux: FloatFieldPlume,
    updraft_entrainment: FloatFieldPlume,
    updraft_detrainment: FloatFieldPlume,
    updraft_liquid: FloatFieldPlume,
    updraft_t: FloatFieldPlume,
    updraft_precipitation: FloatFieldPlume,
    downdraft_precipitation: FloatFieldPlume,
    source_condensate: FloatField,
    pressure: FloatField,
    vapor: FloatField,
    dz: FloatField,
    air_density: FloatField,
    local_w_subgrid: FloatField,
    host_w_subgrid: FloatField,
    host_entrainment: FloatField,
    host_condensate_source: FloatField,
    host_detrained_mass_flux: FloatField,
    host_base_mass_flux: FloatField,
    host_total_mass_flux: FloatField,
    host_total_water_flux: FloatField,
    host_entrainment_parameter: FloatField,
    host_omega_updraft: FloatField,
    host_condensate: FloatField,
    host_precipitation_generated: FloatField,
    host_updraft_fraction: FloatField,
    esw: GlobalTable_saturation_tables,
    estlqu: Float,
) -> None:
    """Accumulate one successful plume's host diagnostics and profiles.

    Driver profiles are bottom-to-top; host profiles are top-to-bottom. The
    feedback layer range includes one host layer above the plume cloud top.
    The liquid-saturation helper follows the existing GF port but is not
    numerically identical to Fortran's MAPL_EQsat.

    Args:
        plume: Plume index in deep, shallow, mid order.
        error_code: Input plume error codes.
        cloud_top: Input zero-based bottom-to-top cloud-top indices.
        base_mass_flux: Input plume cloud-base mass flux [kg m-2 s-1].
        downdraft_efficiency: Input plume downdraft efficiency.
        updraft_mass_flux: Input normalized updraft mass-flux profiles.
        downdraft_mass_flux: Input normalized downdraft mass-flux profiles.
        updraft_entrainment: Input updraft entrainment profiles.
        updraft_detrainment: Input updraft detrainment profiles.
        updraft_liquid: Input updraft cloud-liquid profiles [kg kg-1].
        updraft_t: Input updraft temperature profiles [K].
        updraft_precipitation: Input updraft precipitation profiles.
        downdraft_precipitation: Input downdraft precipitation profiles.
        source_condensate: Input aggregated condensate tendency.
        pressure: Input bottom-to-top pressure [Pa].
        vapor: Input bottom-to-top water-vapor mixing ratio [kg kg-1].
        dz: Input host-order layer thickness [m].
        air_density: Input host-order air density [kg m-3].
        local_w_subgrid: Input bottom-to-top plume subgrid velocity [m s-1].
        host_w_subgrid: Input/output host subgrid velocity [m s-1].
        host_entrainment: Output plume entrainment [m-1] where defined.
        host_condensate_source: Output host condensate source [kg m-2 s-1].
        host_detrained_mass_flux: Input/output host detrained mass flux.
        host_base_mass_flux: Input/output host cloud-base mass-flux profile.
        host_total_mass_flux: Input/output total mass flux at host interfaces.
        host_total_water_flux: Input/output total-water flux at host interfaces.
        host_entrainment_parameter: Input/output summed entrainment [m-1].
        host_omega_updraft: Input/output updraft pressure velocity [hPa s-1].
        host_condensate: Input/output grid-mean convective condensate.
        host_precipitation_generated: Input/output generated precipitation.
        host_updraft_fraction: Input/output updraft area fraction.
        esw: Input liquid-saturation vapor-pressure table.
        estlqu: Input liquid table lower bound.
    """
    from __externals__ import DTIME, ZERO_DIFF_VVEL, k_end

    with computation(FORWARD), interval(...):
        if error_code[0, 0][plume] == 0 and K >= k_end - cloud_top[0, 0][plume] - 1:
            up = updraft_mass_flux.at(K=k_end - K, ddim=[plume])
            down = downdraft_mass_flux.at(K=k_end - K, ddim=[plume])
            xmb = base_mass_flux[0, 0][plume]
            edt = downdraft_efficiency[0, 0][plume]

            # Deep convective total water flux
            qsat, _ = saturation_specific_humidity_liquid_surface(
                esw=esw,
                lqu=estlqu,
                t=updraft_t.at(K=k_end - K, ddim=[plume]),
                p=pressure.at(K=k_end - K),
            )
            qsat = qsat + updraft_liquid.at(K=k_end - K, ddim=[plume]) / 0.033
            host_total_water_flux[0, 0, 1] = host_total_water_flux[
                0, 0, 1
            ] + xmb * up * (qsat - vapor.at(K=k_end - K))

            # Total convective mass flux
            host_total_mass_flux[0, 0, 1] = (
                host_total_mass_flux[0, 0, 1] + (up + down * edt) * xmb
            )

    with computation(PARALLEL), interval(...):
        if error_code[0, 0][plume] == 0:
            up = updraft_mass_flux.at(K=k_end - K, ddim=[plume])
            xmb = base_mass_flux[0, 0][plume]
            edt = downdraft_efficiency[0, 0][plume]
            if K >= k_end - cloud_top[0, 0][plume] - 1:
                # Sub-grid vertical velocity
                if ZERO_DIFF_VVEL == 1:
                    host_w_subgrid = local_w_subgrid.at(K=k_end - K)

                # Convective condensate source (kg m-2 s-1)
                host_condensate_source = (
                    source_condensate.at(K=k_end - K) * dz * air_density
                )

                # Updraft and detrainment mass fluxes
                host_detrained_mass_flux = (
                    host_detrained_mass_flux
                    + updraft_detrainment.at(K=k_end - K, ddim=[plume]) * xmb
                )
                host_base_mass_flux = host_base_mass_flux + up * xmb

                # Entrainment profiles and updraft areal fraction
                if up > 1.0e-6:
                    entrainment = updraft_entrainment.at(K=k_end - K, ddim=[plume]) / (
                        dz * up
                    )
                    host_entrainment = entrainment
                    host_entrainment_parameter = (
                        host_entrainment_parameter + entrainment
                    )
                    host_omega_updraft = -0.2
                    host_updraft_fraction = 0.033

                # Grid mean convective condensate
                host_condensate = host_condensate + updraft_liquid.at(
                    K=k_end - K, ddim=[plume]
                )

                # Convective precipitation generation
                host_precipitation_generated = host_precipitation_generated + (
                    updraft_precipitation.at(K=k_end - K, ddim=[plume])
                    + edt * downdraft_precipitation.at(K=k_end - K, ddim=[plume])
                ) * xmb * DTIME / (dz * air_density)


class CumulusParameterizationPostprocessing(NDSLRuntime):
    """Aggregate the plume outputs and feed the supported results to the host."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: CumulusParameterizationConfig,
        number_of_tracers: int | None,
    ) -> None:
        """Construct post-plume aggregation and feedback stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory for consistency with the other phases.
            config: GF configuration.
            scheme_config: GF2020 scheme controls.
            number_of_tracers: Number of chemistry species, or None when absent.
        """
        super().__init__(stencil_factory)
        self._config = config
        self._scheme_config = scheme_config
        self._number_of_tracers = number_of_tracers
        saturation_tables = get_saturation_vapor_pressure_table(stencil_factory)
        self._esw = saturation_tables.esw
        self._estlqu = saturation_tables.lqu

        self._select_columns = stencil_factory.from_dims_halo(
            func=_select_columns,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "DEEP": config.DEEP,
                "SHALLOW": config.SHALLOW,
                "MID": config.CONGESTUS,
            },
        )
        self._aggregate_tendency = stencil_factory.from_dims_halo(
            func=_aggregate_tendency,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"MOMENTUM": False},
        )
        self._aggregate_momentum = stencil_factory.from_dims_halo(
            func=_aggregate_tendency,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"MOMENTUM": True},
        )
        self._feedback_precipitation = stencil_factory.from_dims_halo(
            func=_feedback_precipitation,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._extract_tendency = stencil_factory.from_dims_halo(
            func=_extract_tendency,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._precipitation_work_functions = stencil_factory.from_dims_halo(
            func=_precipitation_work_functions,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._plume_column_diagnostics = stencil_factory.from_dims_halo(
            func=_plume_column_diagnostics,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "HAS_PLUMES": max(config.DEEP, config.SHALLOW, config.CONGESTUS) > 0
            },
        )
        self._extract_plume_profiles = stencil_factory.from_dims_halo(
            func=_extract_plume_profiles,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._plume_profiles = stencil_factory.from_dims_halo(
            func=_plume_profiles,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "DTIME": config.DTIME,
                "ZERO_DIFF_VVEL": scheme_config.triggers.ZERO_DIFF_VVEL,
            },
        )
        self._set_value = stencil_factory.from_dims_halo(
            func=set_value,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._copy_2d = stencil_factory.from_dims_halo(
            func=copy_2d,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        # A zero tracer count corresponds to an empty Fortran species loop.
        if config.USE_TRACER_TRANSP == 1 and number_of_tracers:
            self._aggregate_chemistry = stencil_factory.from_dims_halo(
                func=_aggregate_chemistry,
                compute_dims=[I_DIM, J_DIM, K_DIM],
                externals={"NUMBER_OF_TRACERS": number_of_tracers},
            )
            self._feedback_chemistry = stencil_factory.from_dims_halo(
                func=_feedback_chemistry,
                compute_dims=[I_DIM, J_DIM, K_DIM],
                externals={
                    "NUMBER_OF_TRACERS": number_of_tracers,
                    "DTIME": config.DTIME,
                    "MIN_TRACER": scheme_config.internal.MIN_TRACER,
                },
            )

    def __call__(
        self,
        locals: CumulusParameterizationLocals,
        tracer_locals: CumulusParameterizationTracerLocals | None,
        chemistry_tracers: Quantity | None,
        surface_rate: Quantity,
        evaporation_sublimation: Local,
        precipitation_flux: Local,
        tendency_t: Quantity,
        tendency_vapor: Quantity,
        tendency_u: Quantity,
        tendency_v: Quantity,
        tendency_liquid_number: Quantity,
        tendency_ice_number: Quantity,
        tendency_liquid: Quantity,
        tendency_ice: Quantity,
        work_function_2: Quantity,
        work_function_3: Quantity,
        work_function_0: Quantity,
        work_function_1: Quantity,
        work_function_boundary_layer: Quantity,
        work_function_inhibition: Quantity,
        timescale_boundary_layer: Quantity,
        timescale_deep: Quantity,
        timescale_mid: Quantity,
        lightning_density: Quantity,
        top_deep: Quantity,
        top_shallow: Quantity,
        top_mid: Quantity,
        base_deep: Quantity,
        base_shallow: Quantity,
        base_mid: Quantity,
        sigma_deep: Quantity,
        sigma_mid: Quantity,
        code_deep: Quantity,
        code_shallow: Quantity,
        code_mid: Quantity,
        w_deep: Quantity,
        w_shallow: Quantity,
        w_mid: Quantity,
        entrainment_deep: Quantity,
        entrainment_shallow: Quantity,
        entrainment_mid: Quantity,
        updraft_deep: Quantity,
        updraft_shallow: Quantity,
        updraft_mid: Quantity,
        downdraft_deep: Quantity,
        condensate_source: Quantity,
        detrained_mass_flux: Quantity,
        base_mass_flux: Quantity,
        total_mass_flux: Quantity,
        total_water_flux: Quantity,
        entrainment_parameter: Quantity,
        omega_updraft: Quantity,
        condensate: Quantity,
        precipitation_generated: Quantity,
        updraft_fraction: Quantity,
    ) -> None:
        """Aggregate plume work and copy the implemented feedback to host fields.

        Args:
            locals: Input/output interface workspace in driver orientation.
            tracer_locals: Optional chemistry workspace in driver orientation.
            chemistry_tracers: Input/output host-order chemistry species.
            surface_rate: Output host surface precipitation rate.
            evaporation_sublimation: Output host-order evaporation and sublimation.
            precipitation_flux: Output host-order precipitation interface flux.
            tendency_t: Output host temperature tendency.
            tendency_vapor: Output host water-vapor tendency.
            tendency_u: Output host zonal momentum tendency.
            tendency_v: Output host meridional momentum tendency.
            tendency_liquid_number: Output host liquid number tendency.
            tendency_ice_number: Output host ice number tendency.
            tendency_liquid: Output host liquid tendency.
            tendency_ice: Output host ice tendency.
            work_function_2: Output mid-plume precipitation diagnostic.
            work_function_3: Output deep-plume precipitation diagnostic.
            work_function_0: Output initial cloud work function.
            work_function_1: Output adjusted cloud work function.
            work_function_boundary_layer: Output boundary-layer work function.
            work_function_inhibition: Output convective inhibition.
            timescale_boundary_layer: Output boundary-layer timescale [s].
            timescale_deep: Output deep-plume timescale [s].
            timescale_mid: Output mid-plume timescale [s].
            lightning_density: Output lightning density diagnostic.
            top_deep: Output deep cloud-top pressure [Pa].
            top_shallow: Output shallow cloud-top pressure [Pa].
            top_mid: Output mid cloud-top pressure [Pa].
            base_deep: Output deep cloud-base mass flux.
            base_shallow: Output shallow cloud-base mass flux.
            base_mid: Output mid cloud-base mass flux.
            sigma_deep: Output deep scale-dependent factor.
            sigma_mid: Output mid scale-dependent factor.
            code_deep: Output deep convection code.
            code_shallow: Output shallow convection code.
            code_mid: Output mid convection code.
            w_deep: Input/output deep subgrid velocity.
            w_shallow: Input/output shallow subgrid velocity.
            w_mid: Input/output mid subgrid velocity.
            entrainment_deep: Output deep entrainment profile.
            entrainment_shallow: Output shallow entrainment profile.
            entrainment_mid: Output mid entrainment profile.
            updraft_deep: Output deep updraft mass-flux profile.
            updraft_shallow: Output shallow updraft mass-flux profile.
            updraft_mid: Output mid updraft mass-flux profile.
            downdraft_deep: Output deep downdraft mass-flux profile.
            condensate_source: Output host condensate source.
            detrained_mass_flux: Input/output host detrained mass flux.
            base_mass_flux: Input/output host cloud-base mass-flux profile.
            total_mass_flux: Input/output total mass flux at host interfaces.
            total_water_flux: Input/output total-water flux at host interfaces.
            entrainment_parameter: Input/output summed entrainment profile.
            omega_updraft: Input/output updraft pressure velocity.
            condensate: Input/output convective condensate profile.
            precipitation_generated: Input/output generated precipitation.
            updraft_fraction: Input/output updraft area fraction.
        """
        # Feedback tendency aggregation & bounding

        # Reset inactive plumes; flag columns with active convection.
        self._select_columns(
            error_code=locals.error_code, do_this_column=locals.do_this_column
        )

        # Accumulate aggregated feedback fields to GEOS host.
        # Thermodynamic tendencies are summed in shallow, deep, mid order.
        # Moisture-tendency bounding is not applied because FIX_NEGATIVES is not
        # yet supported.
        for plume_field, source in (
            (locals.plume_t_tendency, locals.source_t),
            (locals.plume_vapor_tendency, locals.source_vapor),
            (locals.plume_condensate_tendency, locals.source_condensate),
            (locals.plume_liquid_number_tendency, locals.source_liquid_number),
            (locals.plume_ice_number_tendency, locals.source_ice_number),
            (locals.plume_liquid_tendency, locals.source_liquid),
            (locals.plume_ice_tendency, locals.source_ice),
        ):
            self._aggregate_tendency(
                plume_tendency=plume_field,
                vapor_fix=locals.feedback.vapor_fix,
                do_this_column=locals.do_this_column,
                source=source,
            )

        # Accumulate momentum transport tendencies in deep, mid, shallow order.
        if self._scheme_config.physics.USE_MOMENTUM_TRANSP > 0:
            for plume_field, source in (
                (locals.plume_u_tendency, locals.source_u),
                (locals.plume_v_tendency, locals.source_v),
            ):
                self._aggregate_momentum(
                    plume_tendency=plume_field,
                    vapor_fix=locals.feedback.vapor_fix,
                    do_this_column=locals.do_this_column,
                    source=source,
                )

        # Extract deep and mid precipitation diagnostics for every column.
        self._precipitation_work_functions(
            precipitation=locals.precipitation,
            vapor_fix=locals.feedback.vapor_fix,
            work_function_2=work_function_2,
            work_function_3=work_function_3,
        )

        # Copy the cloud-work, timescale, and lightning diagnostics from the plume loop.
        for source, output in (
            (locals.work_function_0, work_function_0),
            (locals.work_function_1, work_function_1),
            (locals.work_function_boundary_layer, work_function_boundary_layer),
            (locals.work_function_inhibition, work_function_inhibition),
            (locals.timescale_boundary_layer, timescale_boundary_layer),
            (locals.timescale_deep, timescale_deep),
            (locals.timescale_mid, timescale_mid),
            (locals.lightning_density, lightning_density),
        ):
            self._copy_2d(input=source, output=output)

        # Aggregate tracer tendencies in deep, mid, shallow order.
        if self._config.USE_TRACER_TRANSP == 1:
            if self._number_of_tracers:
                tracers = cast(CumulusParameterizationTracerLocals, tracer_locals)
                self._aggregate_chemistry(
                    deep=tracers.tendency_deep,
                    mid=tracers.tendency_mid,
                    shallow=tracers.tendency_shallow,
                    vapor_fix=locals.feedback.vapor_fix,
                    do_this_column=locals.do_this_column,
                    source=tracers.source,
                )

        # Feedback tendencies to GEOS host model
        if self._scheme_config.internal.FEED_3DMODEL:
            # Basic precipitation & evaporative feedbacks, reversed to host order.
            self._feedback_precipitation(
                do_this_column=locals.do_this_column,
                precipitation_rate=locals.precipitation_rate,
                evaporation_sublimation=locals.evaporation_sublimation,
                precipitation_flux=locals.precipitation_flux,
                surface_rate=surface_rate,
                host_evaporation_sublimation=evaporation_sublimation,
                host_precipitation_flux=precipitation_flux,
            )

            # Tracer chemistry feedbacks, bounded by the minimum concentration.
            if self._config.USE_TRACER_TRANSP == 1:
                if self._number_of_tracers:
                    tracers = cast(CumulusParameterizationTracerLocals, tracer_locals)
                    self._feedback_chemistry(
                        source=tracers.source,
                        do_this_column=locals.do_this_column,
                        tracers=cast(Quantity, chemistry_tracers),
                    )

            # Reset sub-grid diagnostics
            # Reset entrainment diagnostics and optionally vertical velocity.
            for entrainment in (entrainment_deep, entrainment_shallow, entrainment_mid):
                self._set_value(field=entrainment, value=MAPL_UNDEF)
            if self._scheme_config.triggers.ZERO_DIFF_VVEL == 1:
                for velocity in (w_deep, w_shallow, w_mid):
                    self._set_value(field=velocity, value=MAPL_UNDEF)

            for plume, enabled, velocity, local_velocity, entrainment in (
                (0, self._config.DEEP, w_deep, locals.w_subgrid_deep, entrainment_deep),
                (
                    1,
                    self._config.SHALLOW,
                    w_shallow,
                    locals.w_subgrid_shallow,
                    entrainment_shallow,
                ),
                (
                    2,
                    self._config.CONGESTUS,
                    w_mid,
                    locals.w_subgrid_mid,
                    entrainment_mid,
                ),
            ):
                if enabled == 1:
                    # Extract plume-specific profiles:
                    # - Sub-grid vertical velocity
                    # - Convective condensate source (kg m-2 s-1)
                    # - Updraft and detrainment mass fluxes
                    # - Total convective mass flux
                    # - Deep convective total water flux
                    # - Entrainment profiles
                    # - Grid mean convective condensate
                    # - Convective precipitation generation
                    # - Updraft areal fraction
                    # Feedback extends one host layer above the cloud top.
                    self._plume_profiles(
                        plume=Int(plume),
                        error_code=locals.error_code,
                        cloud_top=locals.cloud_top_level,
                        base_mass_flux=locals.cloud_base_mass_flux,
                        downdraft_efficiency=locals.downdraft_efficiency,
                        updraft_mass_flux=locals.updraft_mass_flux,
                        downdraft_mass_flux=locals.downdraft_mass_flux,
                        updraft_entrainment=locals.updraft_entrainment,
                        updraft_detrainment=locals.updraft_detrainment,
                        updraft_liquid=locals.updraft_liquid,
                        updraft_t=locals.updraft_t,
                        updraft_precipitation=locals.updraft_precipitation,
                        downdraft_precipitation=locals.downdraft_precipitation,
                        source_condensate=locals.source_condensate,
                        pressure=locals.p,
                        vapor=locals.vapor,
                        dz=locals.dz,
                        air_density=locals.air_density,
                        local_w_subgrid=local_velocity,
                        host_w_subgrid=velocity,
                        host_entrainment=entrainment,
                        host_condensate_source=condensate_source,
                        host_detrained_mass_flux=detrained_mass_flux,
                        host_base_mass_flux=base_mass_flux,
                        host_total_mass_flux=total_mass_flux,
                        host_total_water_flux=total_water_flux,
                        host_entrainment_parameter=entrainment_parameter,
                        host_omega_updraft=omega_updraft,
                        host_condensate=condensate,
                        host_precipitation_generated=precipitation_generated,
                        host_updraft_fraction=updraft_fraction,
                        esw=self._esw,
                        estlqu=self._estlqu,
                    )

        # Diagnostics & final tendency extraction
        # Extract each plume's cloud-top pressure, cloud-base mass flux, sigma,
        # and convection code. Convert error codes for host output: 0 becomes 1,
        # values greater than 1 become 0, and the inactive sentinel is retained.
        for plume, enabled, top, base, sigma, code, updraft in (
            (
                0,
                self._config.DEEP,
                top_deep,
                base_deep,
                sigma_deep,
                code_deep,
                updraft_deep,
            ),
            (
                1,
                self._config.SHALLOW,
                top_shallow,
                base_shallow,
                sigma_deep,
                code_shallow,
                updraft_shallow,
            ),
            (
                2,
                self._config.CONGESTUS,
                top_mid,
                base_mid,
                sigma_mid,
                code_mid,
                updraft_mid,
            ),
        ):
            self._plume_column_diagnostics(
                plume=Int(plume),
                enabled=Int(enabled),
                error_code=locals.error_code,
                cloud_top=locals.cloud_top_level,
                pressure=locals.p,
                base_mass_flux=locals.cloud_base_mass_flux,
                sigma=locals.scale_dependence,
                host_top_pressure=top,
                host_base_mass_flux=base,
                host_sigma=sigma,
                host_code=code,
            )
            if enabled == 1:
                self._extract_plume_profiles(
                    plume=Int(plume),
                    error_code=locals.error_code,
                    base_mass_flux=locals.cloud_base_mass_flux,
                    downdraft_efficiency=locals.downdraft_efficiency,
                    updraft_mass_flux=locals.updraft_mass_flux,
                    downdraft_mass_flux=locals.downdraft_mass_flux,
                    host_updraft_profile=updraft,
                    host_downdraft_profile=downdraft_deep,
                )

        # Extract grid-scale tendencies in host vertical order.
        if max(self._config.DEEP, self._config.SHALLOW, self._config.CONGESTUS) > 0:
            for source, tendency in (
                (locals.source_t, tendency_t),
                (locals.source_vapor, tendency_vapor),
                (locals.source_u, tendency_u),
                (locals.source_v, tendency_v),
                (locals.source_liquid_number, tendency_liquid_number),
                (locals.source_ice_number, tendency_ice_number),
                (locals.source_liquid, tendency_liquid),
                (locals.source_ice, tendency_ice),
            ):
                self._extract_tendency(source=source, tendency=tendency)
