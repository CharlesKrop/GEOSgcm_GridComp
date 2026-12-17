from ndsl import Local, NDSLRuntime, Quantity, QuantityFactory, StencilFactory, ndsl_log
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, PARALLEL, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ
from ndsl.stencils.basic_operations import copy

from pyMoist.convection.gf.config import GFConfig
from pyMoist.shared.atmos_recipes import fill_negative_q
from pyMoist.shared.cloud_processes import ice_fraction


def _partition_convection(
    t: FloatField,
    dt_dt: FloatField,
    convection_fraction: FloatFieldIJ,
    surface_type: FloatFieldIJ,
    mass: FloatField,
    condensate_source: FloatField,
    detrained_mass_flux: FloatField,
    dliquid_dt: FloatField,
    dice_dt: FloatField,
    dcloud_fraction_dt: FloatField,
    ice_fraction_out: FloatField,
    evaporation_sublimation: FloatField,
    evaporation: FloatField,
    sublimation: FloatField,
    precipitation_flux: FloatField,
    liquid_flux: FloatField,
    ice_flux: FloatField,
) -> None:
    """Partition convective detrainment and precipitation by phase.

    Args:
        t: Layer temperature [K].
        dt_dt: Deep-convective temperature tendency [K s-1].
        convection_fraction: Horizontal convective fraction.
        surface_type: Horizontal surface category.
        mass: Layer mass per unit area [kg m-2].
        condensate_source: Condensate source [kg m-2 s-1], updated in two-moment mode.
        detrained_mass_flux: Detrained mass flux [kg m-2 s-1].
        dliquid_dt: Liquid tendency [kg kg-1 s-1], output in one-moment mode.
        dice_dt: Ice tendency [kg kg-1 s-1], output in one-moment mode.
        dcloud_fraction_dt: Output cloud-fraction tendency [s-1].
        ice_fraction_out: Output layer ice fraction.
        evaporation_sublimation: Total precipitation evaporation and sublimation [kg kg-1 s-1].
        evaporation: Output liquid precipitation evaporation [kg kg-1 s-1].
        sublimation: Output ice precipitation sublimation [kg kg-1 s-1].
        precipitation_flux: Total precipitation flux at interfaces [kg m-2 s-1].
        liquid_flux: Output liquid precipitation flux at interfaces [kg m-2 s-1].
        ice_flux: Output ice precipitation flux at interfaces [kg m-2 s-1].
    """
    from __externals__ import DTIME, ICE_POLYNOMIAL, SCLM_DEEP, USE_TWO_MOMENT

    with computation(PARALLEL), interval(...):
        if USE_TWO_MOMENT:
            total = dliquid_dt + dice_dt
            if total > 1.0e-30:
                ice_fraction_out = dice_dt / total
            else:
                ice_fraction_out = ice_fraction(
                    t + dt_dt * DTIME, convection_fraction, surface_type, ICE_POLYNOMIAL
                )
            condensate_source = total * mass
        else:
            ice_fraction_out = ice_fraction(
                t + dt_dt * DTIME, convection_fraction, surface_type, ICE_POLYNOMIAL
            )
            total = condensate_source / mass
            dliquid_dt = (1.0 - ice_fraction_out) * total
            dice_dt = ice_fraction_out * total
        dcloud_fraction_dt = detrained_mass_flux * SCLM_DEEP / mass
        sublimation = evaporation_sublimation * ice_fraction_out
        evaporation = evaporation_sublimation * (1.0 - ice_fraction_out)

    with computation(FORWARD), interval(...):
        ice_flux[0, 0, 1] = precipitation_flux[0, 0, 1] * ice_fraction_out
        liquid_flux[0, 0, 1] = precipitation_flux[0, 0, 1] * (1.0 - ice_fraction_out)


def _rain_source(precipitation_generated: FloatField, rain_source: FloatField) -> None:
    """Convert generated precipitation [kg kg-1] to a rate [kg kg-1 s-1].

    Args:
        precipitation_generated: Layer precipitation generated during the GF interval.
        rain_source: Output layer precipitation source.
    """
    from __externals__ import DTIME

    with computation(PARALLEL), interval(...):
        rain_source = precipitation_generated / DTIME


def _cloud_water_path(
    condensate: FloatField, mass: FloatField, water_path: FloatFieldIJ
) -> None:
    """Integrate convective condensate over all layers.

    Args:
        condensate: Convective condensate mixing ratio [kg kg-1].
        mass: Layer mass per unit area [kg m-2].
        water_path: Output column cloud water path [kg m-2].
    """
    with computation(FORWARD), interval(0, 1):
        water_path = 0.0
    with computation(FORWARD), interval(...):
        water_path = water_path + condensate * mass


def _apply_tendencies(
    u: FloatField,
    v: FloatField,
    t: FloatField,
    vapor: FloatField,
    convective_liquid: FloatField,
    convective_ice: FloatField,
    convective_cloud_fraction: FloatField,
    du_dt: FloatField,
    dv_dt: FloatField,
    dt_dt: FloatField,
    dvapor_dt: FloatField,
    dliquid_dt: FloatField,
    dice_dt: FloatField,
    dcloud_fraction_dt: FloatField,
) -> None:
    """Apply held deep-convection tendencies for one Moist timestep.

    Args:
        u: Zonal wind [m s-1], updated in place.
        v: Meridional wind [m s-1], updated in place.
        t: Temperature [K], updated in place.
        vapor: Water-vapor mixing ratio, updated in place.
        convective_liquid: Convective liquid mixing ratio, updated in place.
        convective_ice: Convective ice mixing ratio, updated in place.
        convective_cloud_fraction: Convective cloud fraction, updated and bounded.
        du_dt: Zonal-wind tendency [m s-2].
        dv_dt: Meridional-wind tendency [m s-2].
        dt_dt: Temperature tendency [K s-1].
        dvapor_dt: Water-vapor tendency [kg kg-1 s-1].
        dliquid_dt: Liquid tendency [kg kg-1 s-1].
        dice_dt: Ice tendency [kg kg-1 s-1].
        dcloud_fraction_dt: Cloud-fraction tendency [s-1].
    """
    from __externals__ import DTIME

    with computation(PARALLEL), interval(...):
        u = u + du_dt * DTIME
        v = v + dv_dt * DTIME
        vapor = vapor + dvapor_dt * DTIME
        t = t + dt_dt * DTIME
        convective_liquid = convective_liquid + dliquid_dt * DTIME
        convective_ice = convective_ice + dice_dt * DTIME
        convective_cloud_fraction = max(
            0.0, min(convective_cloud_fraction + dcloud_fraction_dt * DTIME, 1.0)
        )


class GFPostprocessing(NDSLRuntime):
    """Complete GF diagnostics on alarm steps and apply held tendencies each Moist step."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
    ) -> None:
        """Compile GF postprocessing.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate temporary fields.
            config: GF interface configuration.
        """
        super().__init__(stencil_factory)

        # Initialize locals
        self._ice_fraction = self.make_local(
            quantity_factory, [I_DIM, J_DIM, K_DIM], Float
        )
        self._dummy = self.make_local(quantity_factory, [I_DIM, J_DIM, K_DIM], Float)

        # Construct stencils
        self._partition = stencil_factory.from_dims_halo(
            func=_partition_convection,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "DTIME": config.DTIME,
                "SCLM_DEEP": config.SCLM_DEEP,
                "USE_TWO_MOMENT": config.USE_GF2020 == 1 and config.USE_CUP_2M_MOISTURE,
                "ICE_POLYNOMIAL": config.ICE_FRACTION_POLYNOMIAL,
            },
        )
        self._rain_source = stencil_factory.from_dims_halo(
            func=_rain_source,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"DTIME": config.DTIME},
        )
        self._cloud_water_path = stencil_factory.from_dims_halo(
            func=_cloud_water_path,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._copy = stencil_factory.from_dims_halo(
            func=copy,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._apply_tendencies = stencil_factory.from_dims_halo(
            func=_apply_tendencies,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"DTIME": config.DTIME},
        )
        self._fill_negative_q = stencil_factory.from_dims_halo(
            func=fill_negative_q,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"DTIME": config.DTIME},
        )

        # Warnings for unimplemented features present in Fortran code
        if config.REPORT_GF_NEGATIVES:
            ndsl_log.warning(
                "[GFDL_1M] negative_adjustment/fill_negative_q requested with debug output, "
                "but NDSL does not support in-stencil prints. "
                "The math has still been applied as expected, "
                "please use NDSL debug tools to see requested values"
            )

    def __call__(
        self,
        alarm_is_ringing: bool,
        t: Quantity,
        u: Quantity,
        v: Quantity,
        vapor: Quantity,
        large_scale_liquid: Quantity,
        convective_liquid: Quantity,
        large_scale_ice: Quantity,
        convective_ice: Quantity,
        convective_cloud_fraction: Quantity,
        convection_fraction: Quantity,
        surface_type: Quantity,
        du_dt: Quantity,
        dv_dt: Quantity,
        dt_dt: Quantity,
        dvapor_dt: Quantity,
        dliquid_dt: Quantity,
        dice_dt: Quantity,
        dcloud_fraction_dt: Quantity,
        condensate_source: Quantity,
        detrained_mass_flux: Quantity,
        condensate: Quantity,
        precipitation_generated: Quantity,
        evaporation_sublimation: Local,
        precipitation_flux: Local,
        evaporation: Quantity,
        sublimation: Quantity,
        liquid_flux: Quantity,
        ice_flux: Quantity,
        ice_fraction_diagnostic: Quantity | None,
        rain_source: Quantity | None,
        water_path: Quantity | None,
        fill_tendency_vapor: Quantity | None,
        fill_tendency_large_scale_liquid: Quantity | None,
        fill_tendency_convective_liquid: Quantity | None,
        fill_tendency_large_scale_ice: Quantity | None,
        fill_tendency_convective_ice: Quantity | None,
        mass: Local,
    ) -> None:
        """Run alarm-dependent diagnostics and the per-step state update.

        All layer fields are cell centered unless noted; tendencies use per-second units.

        Args:
            alarm_is_ringing: Whether GF calculated fresh convection this step.
            t: Temperature [K], updated in place.
            u: Zonal wind [m s-1], updated in place.
            v: Meridional wind [m s-1], updated in place.
            vapor: Water-vapor mixing ratio, updated in place.
            large_scale_liquid: Large-scale liquid mixing ratio, cleaned in place.
            convective_liquid: Convective liquid mixing ratio, updated and cleaned.
            large_scale_ice: Large-scale ice mixing ratio, cleaned in place.
            convective_ice: Convective ice mixing ratio, updated and cleaned.
            convective_cloud_fraction: Convective cloud fraction, updated in place.
            convection_fraction: Horizontal fraction used by the ice partition.
            surface_type: Horizontal surface category.
            du_dt: Deep zonal-wind tendency [m s-2].
            dv_dt: Deep meridional-wind tendency [m s-2].
            dt_dt: Deep temperature tendency [K s-1].
            dvapor_dt: Deep vapor mixing-ratio tendency.
            dliquid_dt: Deep liquid tendency, updated in one-moment mode.
            dice_dt: Deep ice tendency, updated in one-moment mode.
            dcloud_fraction_dt: Output deep cloud-fraction tendency.
            condensate_source: Deep condensate source, updated in two-moment mode.
            detrained_mass_flux: Deep detrained mass flux [kg m-2 s-1].
            condensate: Deep convective condensate mixing ratio.
            precipitation_generated: Precipitation generated during the GF interval [kg kg-1].
            evaporation_sublimation: Total precipitation evaporation and sublimation.
            precipitation_flux: Total interface precipitation flux [kg m-2 s-1].
            evaporation: Output liquid precipitation evaporation.
            sublimation: Output ice precipitation sublimation.
            liquid_flux: Output liquid precipitation flux at interfaces.
            ice_flux: Output ice precipitation flux at interfaces.
            ice_fraction_diagnostic: Optional output ice fraction.
            rain_source: Optional output generated-precipitation rate.
            water_path: Optional output column convective cloud water path.
            fill_vapor: Optional vapor cleanup tendency.
            fill_large_scale_liquid: Optional large-scale liquid cleanup tendency.
            fill_convective_liquid: Optional convective liquid cleanup tendency.
            fill_large_scale_ice: Optional large-scale ice cleanup tendency.
            fill_convective_ice: Optional convective ice cleanup tendency.
            mass: Layer mass per unit area from preprocessing [kg m-2].
        """
        if alarm_is_ringing:
            self._partition(
                t=t,
                dt_dt=dt_dt,
                convection_fraction=convection_fraction,
                surface_type=surface_type,
                mass=mass,
                condensate_source=condensate_source,
                detrained_mass_flux=detrained_mass_flux,
                dliquid_dt=dliquid_dt,
                dice_dt=dice_dt,
                dcloud_fraction_dt=dcloud_fraction_dt,
                ice_fraction_out=self._ice_fraction,
                evaporation_sublimation=evaporation_sublimation,
                evaporation=evaporation,
                sublimation=sublimation,
                precipitation_flux=precipitation_flux,
                liquid_flux=liquid_flux,
                ice_flux=ice_flux,
            )
            if ice_fraction_diagnostic is not None:
                self._copy(input=self._ice_fraction, output=ice_fraction_diagnostic)
            if rain_source is not None:
                self._rain_source(
                    precipitation_generated=precipitation_generated,
                    rain_source=rain_source,
                )
            if water_path is not None:
                self._cloud_water_path(
                    condensate=condensate, mass=mass, water_path=water_path
                )

        self._apply_tendencies(
            u=u,
            v=v,
            t=t,
            vapor=vapor,
            convective_liquid=convective_liquid,
            convective_ice=convective_ice,
            convective_cloud_fraction=convective_cloud_fraction,
            du_dt=du_dt,
            dv_dt=dv_dt,
            dt_dt=dt_dt,
            dvapor_dt=dvapor_dt,
            dliquid_dt=dliquid_dt,
            dice_dt=dice_dt,
            dcloud_fraction_dt=dcloud_fraction_dt,
        )

        # if the tendencies are provided, fill negative values accordingly,
        # otherwise pass a dummy field to satisfy the stencil and discard the output
        if fill_tendency_vapor is not None:
            self._fill_negative_q(
                q=vapor, dqdt=fill_tendency_vapor, mass=mass, fill_dqdt=True
            )
        else:
            self._fill_negative_q(q=vapor, dqdt=self._dummy, mass=mass, fill_dqdt=False)
        if fill_tendency_large_scale_liquid is not None:
            self._fill_negative_q(
                q=large_scale_liquid,
                dqdt=fill_tendency_large_scale_liquid,
                mass=mass,
                fill_dqdt=True,
            )
        else:
            self._fill_negative_q(
                q=large_scale_liquid, dqdt=self._dummy, mass=mass, fill_dqdt=False
            )
        if fill_tendency_convective_liquid is not None:
            self._fill_negative_q(
                q=convective_liquid,
                dqdt=fill_tendency_convective_liquid,
                mass=mass,
                fill_dqdt=True,
            )
        else:
            self._fill_negative_q(
                q=convective_liquid, dqdt=self._dummy, mass=mass, fill_dqdt=False
            )
        if fill_tendency_large_scale_ice is not None:
            self._fill_negative_q(
                q=large_scale_ice,
                dqdt=fill_tendency_large_scale_ice,
                mass=mass,
                fill_dqdt=True,
            )
        else:
            self._fill_negative_q(
                q=large_scale_ice, dqdt=self._dummy, mass=mass, fill_dqdt=False
            )
        if fill_tendency_convective_ice is not None:
            self._fill_negative_q(
                q=convective_ice,
                dqdt=fill_tendency_convective_ice,
                mass=mass,
                fill_dqdt=True,
            )
        else:
            self._fill_negative_q(
                q=convective_ice, dqdt=self._dummy, mass=mass, fill_dqdt=False
            )
