from ndsl import Local, NDSLRuntime, Quantity, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.gt4py import FORWARD, K, PARALLEL, computation, floor, interval, sqrt
from ndsl.dsl.typing import FloatField, FloatFieldIJ
from ndsl.stencils.basic_operations_2d import copy_2d

from pyMoist.constants import MAPL_GRAV, MAPL_KAPPA, MAPL_P00, MAPL_RDRY, MAPL_VIREPS
from pyMoist.convection.gf.config import GFConfig
from pyMoist.saturation_tables import GlobalTable_saturation_tables, SaturationVaporPressureTable, saturation_specific_humidity


def _derive_state(
    z_interface: FloatField,
    p_interface: FloatField,
    t: FloatField,
    edge_height_above_surface: FloatField,
    p: FloatField,
    p_kappa: FloatField,
    layer_height_above_surface: FloatField,
    th: FloatField,
    mass: FloatField,
) -> None:
    """Derive the pressure, height, potential temperature, and mass fields.

    Args:
        z_interface: Geopotential height at layer interfaces.
        p_interface: Pressure at layer interfaces in pascals.
        t: Layer temperature in kelvins.
        edge_height_above_surface: Output interface height relative to the surface.
        p: Output layer-center pressure in pascals.
        p_kappa: Output Exner function at layer centers.
        layer_height_above_surface: Output layer-center height relative to the surface.
        th: Output potential temperature.
        mass: Output layer mass per unit area.
    """

    from __externals__ import k_end

    with computation(PARALLEL), interval(...):
        edge_height_above_surface = z_interface - z_interface.at(K=k_end)

    with computation(PARALLEL), interval(0, -1):
        p = 0.5 * (p_interface + p_interface[0, 0, 1])
        p_kappa = (p / MAPL_P00) ** MAPL_KAPPA
        layer_height_above_surface = 0.5 * (edge_height_above_surface + edge_height_above_surface[0, 0, 1])
        th = t / p_kappa
        mass = (p_interface[0, 0, 1] - p_interface) / MAPL_GRAV


def _compute_vertical_velocity(
    omega: FloatField,
    p: FloatField,
    t: FloatField,
    mixing_ratio: FloatField,
    w: FloatField,
) -> None:
    """Convert pressure velocity to the vertical velocity used by GF2020.

    Args:
        omega: Pressure vertical velocity in pascals per second.
        p: Layer-center pressure in pascals.
        t: Layer temperature in kelvins.
        mixing_ratio: Water-vapor mixing ratio.
        w: Output effective vertical velocity in meters per second.
    """

    with computation(PARALLEL), interval(...):
        w = -omega / (MAPL_GRAV * p / (MAPL_RDRY * t * (1.0 + MAPL_VIREPS * mixing_ratio)))


def _compute_tpwi(
    mixing_ratio: FloatField,
    mass: FloatField,
    t: FloatField,
    p: FloatField,
    esx: GlobalTable_saturation_tables,
    precipitable_water: FloatFieldIJ,
    saturation_precipitable_water: FloatFieldIJ,
) -> None:
    """Compute total and saturation total precipitable water.

    Args:
        mixing_ratio: Water-vapor mixing ratio.
        mass: Layer mass per unit area.
        t: Layer temperature in kelvins.
        p: Layer-center pressure in pascals.
        esx: Saturation vapor pressure lookup table.
        precipitable_water: Output column-integrated water vapor.
        saturation_precipitable_water: Output column-integrated saturation water vapor.
    """

    with computation(FORWARD), interval(0, 1):
        precipitable_water = 0.0
        saturation_precipitable_water = 0.0
        qsat, _ = saturation_specific_humidity(t, p, esx)
        precipitable_water = mixing_ratio * mass
        saturation_precipitable_water = qsat * mass

    with computation(FORWARD), interval(1, -1):
        qsat, _ = saturation_specific_humidity(t, p, esx)
        precipitable_water = precipitable_water + mixing_ratio * mass
        saturation_precipitable_water = saturation_precipitable_water + qsat * mass


def _compute_stochastic_multiplier(
    t: FloatField,
    stochastic_multiplier: FloatFieldIJ,
) -> None:
    """Compute reproducible stochastic variability for GF convection.

    Args:
        t: Layer temperature in kelvins.
        stochastic_multiplier: Output stochastic convection multiplier.
    """

    from __externals__ import STOCHASTIC_CNV, STOCH_BOT, STOCH_TOP, k_end

    with computation(FORWARD), interval(0, 1):
        seedini: FloatFieldIJ = 0.0
        seedcnv: FloatFieldIJ = 0.0

        if STOCHASTIC_CNV:
            seedini = 1000000.0 * (100.0 * t.at(K=k_end) - floor(100.0 * t.at(K=k_end)))
            seedcnv = sqrt(max(min(seedini / 1000000.0, 1.0), 0.0))
            seedcnv = sqrt(1.0 - (1.0 - seedcnv)) * (STOCH_TOP - STOCH_BOT) + STOCH_BOT
        else:
            seedcnv = 1.0

        stochastic_multiplier = seedcnv


def _compute_sgs_vvel(
    edge_height_above_surface: FloatField,
    w: FloatField,
    buoyancy: FloatField,
    w_subgrid_deep: FloatField,
    w_subgrid_mid: FloatField,
    w_subgrid_shallow: FloatField,
) -> None:
    """Compute GF2020's effective subgrid vertical velocities.

    Args:
        edge_height_above_surface: Interface height relative to the surface.
        w: Resolved vertical velocity in meters per second.
        buoyancy: Environmental buoyancy in meters per second squared.
        w_subgrid_deep: Output deep-plume effective vertical velocity.
        w_subgrid_mid: Output congestus-plume effective vertical velocity.
        w_subgrid_shallow: Output shallow-plume effective vertical velocity.
    """

    with computation(PARALLEL), interval(...):
        dz = edge_height_above_surface[0, 0, 1] - edge_height_above_surface
        B = max(buoyancy, 0.0)

        Ldeep = min(1000.0, max(200.0, 2.0 * dz))
        Lmid = min(600.0, max(150.0, 1.5 * dz))
        Lshal = min(300.0, max(75.0, dz))

        w_subgrid_deep = max(sqrt(w * w + 2.0 * B * Ldeep), 0.1)
        w_subgrid_mid = max(sqrt(w * w + 2.0 * B * Lmid), 0.1)
        w_subgrid_shallow = max(sqrt(w * w + 2.0 * B * Lshal), 0.1)


def _prepare_area_and_outputs(
    area: FloatFieldIJ,
    convection_fraction: FloatFieldIJ,
    adjusted_area: FloatFieldIJ,
    dliquid_dt: FloatField,
    dice_dt: FloatField,
    ddroplet_number_dt: FloatField,
    dice_number_dt: FloatField,
) -> None:
    """Apply the GF area adjustment and clear fields initialized before GF2020.

    Args:
        area: Grid-cell area in square meters.
        convection_fraction: Diagnosed convective fraction.
        adjusted_area: Output area after the GF scale-dependence adjustment.
        dliquid_dt: Output liquid-water convective tendency, initialized to zero.
        dice_dt: Output ice-water convective tendency, initialized to zero.
        ddroplet_number_dt: Output convective droplet number tendency, initialized to zero.
        dice_number_dt: Output convective ice number tendency, initialized to zero.
    """
    from __externals__ import GF_MIN_AREA

    with computation(FORWARD), interval(0, 1):
        if GF_MIN_AREA > 0.0:
            if area > GF_MIN_AREA:
                adjusted_area = GF_MIN_AREA * convection_fraction + area * (1.0 - convection_fraction)
            else:
                adjusted_area = area
        elif GF_MIN_AREA < 0.0:
            if area > -GF_MIN_AREA:
                adjusted_area = area * convection_fraction - GF_MIN_AREA * (1.0 - convection_fraction)
            else:
                adjusted_area = area
        else:
            adjusted_area = area

    with computation(PARALLEL), interval(...):
        dliquid_dt = 0.0
        dice_dt = 0.0
        ddroplet_number_dt = 0.0
        dice_number_dt = 0.0


class GFPreprocessing(NDSLRuntime):
    """Prepare the fields consumed by the GF2020 interface."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        saturation_tables: SaturationVaporPressureTable,
    ) -> None:
        """Build the GF preprocessing stencils.

        Args:
            stencil_factory: Factory used to compile NDSL stencils.
            quantity_factory: Factory providing the vertical domain size.
            config: GF interface configuration.
            saturation_tables: Saturation vapor pressure lookup tables.
        """
        super().__init__(stencil_factory)

        # make configuration visible at runtime
        self._config = config

        # make saturation table data visible at runtime
        # NOTE: this is an orchestration workaround. Direct call to
        #   `self.tables.X` fails closure capture for
        #   argument reconstruction at call time
        self._saturation_tables = saturation_tables
        self._esx = saturation_tables.esx

        # construct stencils
        self._derive_state = stencil_factory.from_dims_halo(
            func=_derive_state,
            compute_dims=[I_DIM, J_DIM, K_INTERFACE_DIM],
            externals={"k_end": quantity_factory.sizer.nz},
        )
        self._compute_vertical_velocity = stencil_factory.from_dims_halo(
            func=_compute_vertical_velocity,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._compute_tpwi = stencil_factory.from_dims_halo(
            func=_compute_tpwi,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._compute_stochastic_multiplier = stencil_factory.from_dims_halo(
            func=_compute_stochastic_multiplier,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "k_end": quantity_factory.sizer.nz - 1,
                "STOCHASTIC_CNV": config.STOCHASTIC_CNV,
                "STOCH_TOP": config.STOCH_TOP,
                "STOCH_BOT": config.STOCH_BOT,
            },
        )
        self._copy_2d = stencil_factory.from_dims_halo(
            func=copy_2d,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._compute_sgs_vvel = stencil_factory.from_dims_halo(
            func=_compute_sgs_vvel,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._prepare_area_and_outputs = stencil_factory.from_dims_halo(
            func=_prepare_area_and_outputs,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"GF_MIN_AREA": config.GF_MIN_AREA},
        )

    def __call__(
        self,
        alarm_is_ringing: bool,
        z_interface: Quantity,
        p_interface: Quantity,
        t: Quantity,
        omega: Quantity,
        mixing_ratio_vapor: Quantity,
        area: Quantity,
        convection_fraction: Quantity,
        buoyancy: Quantity,
        edge_height_above_surface: Local | Quantity,
        p: Local | Quantity,
        p_kappa: Local | Quantity,
        layer_height_above_surface: Local | Quantity,
        th: Local | Quantity,
        mass: Local | Quantity,
        w: Local | Quantity,
        adjusted_area: Local | Quantity,
        w_subgrid_deep: Quantity,
        w_subgrid_mid: Quantity,
        w_subgrid_shallow: Quantity,
        dliquid_dt: Quantity,
        dice_dt: Quantity,
        ddroplet_number_dt: Quantity,
        dice_number_dt: Quantity,
        precipitable_water: Quantity,
        saturation_precipitable_water: Quantity,
        stochastic_multiplier: Local | Quantity,
        stochastic_multiplier_diagnostic: Quantity | None,
    ) -> None:
        """Prepare all fields required before the going to the GF2020 cumulus parameterization scheme.

        Args:
            alarm_is_ringing: Whether GF will run on this Moist timestep.
            z_interface: Geopotential height at layer interfaces.
            p_interface: Pressure at layer interfaces in pascals.
            t: Layer temperature in kelvins.
            omega: Pressure vertical velocity in pascals per second.
            mixing_ratio_vapor: Water-vapor mixing ratio.
            area: Grid-cell area in square meters.
            convection_fraction: Diagnosed convective fraction.
            buoyancy: Environmental buoyancy.
            edge_height_above_surface: Output interface height relative to the surface [m].
            p: Output layer-center pressure [Pa].
            p_kappa: Output layer-center Exner function.
            layer_height_above_surface: Output layer-center height relative to the surface [m].
            th: Output potential temperature [K].
            mass: Output layer mass per unit area [kg m-2].
            w: Output effective vertical velocity [m s-1].
            adjusted_area: Output area adjusted for GF scale dependence [m2].
            w_subgrid_deep: Output deep-plume effective vertical velocity [m s-1].
            w_subgrid_mid: Output congestus-plume effective vertical velocity [m s-1].
            w_subgrid_shallow: Output shallow-plume effective vertical velocity [m s-1].
            dliquid_dt: Output liquid-water convective tendency.
            dice_dt: Output ice-water convective tendency.
            ddroplet_number_dt: Output convective droplet number tendency.
            dice_number_dt: Output convective ice number tendency.
            precipitable_water: Output column-integrated water vapor.
            saturation_precipitable_water: Output column-integrated saturation water vapor.
            stochastic_multiplier: Output multiplier used by GF2020.
            stochastic_multiplier_diagnostic: Optional multiplier diagnostic output.
        """
        self._derive_state(
            z_interface=z_interface,
            p_interface=p_interface,
            t=t,
            edge_height_above_surface=edge_height_above_surface,
            p=p,
            p_kappa=p_kappa,
            layer_height_above_surface=layer_height_above_surface,
            th=th,
            mass=mass,
        )
        if alarm_is_ringing:
            self._prepare_area_and_outputs(
                area=area,
                convection_fraction=convection_fraction,
                adjusted_area=adjusted_area,
                dliquid_dt=dliquid_dt,
                dice_dt=dice_dt,
                ddroplet_number_dt=ddroplet_number_dt,
                dice_number_dt=dice_number_dt,
            )
            self._compute_tpwi(
                mixing_ratio=mixing_ratio_vapor,
                mass=mass,
                t=t,
                p=p,
                esx=self._esx,
                precipitable_water=precipitable_water,
                saturation_precipitable_water=saturation_precipitable_water,
            )
            self._compute_stochastic_multiplier(stochastic_multiplier=stochastic_multiplier, t=t)
            if stochastic_multiplier_diagnostic is not None:
                self._copy_2d(input=stochastic_multiplier, output=stochastic_multiplier_diagnostic)

            if self._config.USE_GF2020:
                self._compute_vertical_velocity(
                    omega=omega,
                    p=p,
                    t=t,
                    mixing_ratio=mixing_ratio_vapor,
                    w=w,
                )
                self._compute_sgs_vvel(
                    edge_height_above_surface=edge_height_above_surface,
                    w=w,
                    buoyancy=buoyancy,
                    w_subgrid_deep=w_subgrid_deep,
                    w_subgrid_mid=w_subgrid_mid,
                    w_subgrid_shallow=w_subgrid_shallow,
                )
