from ndsl import NDSLRuntime, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.gt4py import FORWARD, K, PARALLEL, computation, floor, interval, sqrt
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ
from ndsl.stencils.basic_operations_2d import copy_2d

from pyMoist.constants import MAPL_GRAV, MAPL_KAPPA, MAPL_P00, MAPL_RDRY, MAPL_VIREPS
from pyMoist.saturation_tables import GlobalTable_saturation_tables, saturation_specific_humidity


def _derive_state(
    ZLE: FloatField,
    PLE: FloatField,
    T: FloatField,
    ZLE0: FloatField,
    PL: FloatField,
    PK: FloatField,
    ZL0: FloatField,
    TH: FloatField,
    MASS: FloatField,
) -> None:
    """Derive the pressure, height, potential temperature, and mass fields.

    Args:
        ZLE: Geopotential height at layer interfaces.
        PLE: Pressure at layer interfaces in pascals.
        T: Layer temperature in kelvins.
        ZLE0: Output interface height relative to the surface.
        PL: Output layer-center pressure in pascals.
        PK: Output Exner function at layer centers.
        ZL0: Output layer-center height relative to the surface.
        TH: Output potential temperature.
        MASS: Output layer mass per unit area.
    """

    from __externals__ import k_end

    with computation(PARALLEL), interval(...):
        ZLE0 = ZLE - ZLE.at(K=k_end)

    with computation(PARALLEL), interval(0, -1):
        PL = 0.5 * (PLE + PLE[0, 0, 1])
        PK = (PL / MAPL_P00) ** MAPL_KAPPA
        ZL0 = 0.5 * (ZLE0 + ZLE0[0, 0, 1])
        TH = T / PK
        MASS = (PLE[0, 0, 1] - PLE) / MAPL_GRAV


def _compute_vertical_velocity(
    OMEGA: FloatField,
    PL: FloatField,
    T: FloatField,
    Q: FloatField,
    TMP3D: FloatField,
) -> None:
    """Convert pressure velocity to the vertical velocity used by GF2020.

    Args:
        OMEGA: Pressure vertical velocity in pascals per second.
        PL: Layer-center pressure in pascals.
        T: Layer temperature in kelvins.
        Q: Water-vapor mixing ratio.
        TMP3D: Output effective vertical velocity in meters per second.
    """

    with computation(PARALLEL), interval(...):
        TMP3D = -OMEGA / (MAPL_GRAV * PL / (MAPL_RDRY * T * (1.0 + MAPL_VIREPS * Q)))


def _compute_tpwi(
    Q: FloatField,
    MASS: FloatField,
    T: FloatField,
    PL: FloatField,
    ESX: GlobalTable_saturation_tables,
    TPWI: FloatFieldIJ,
    TPWI_star: FloatFieldIJ,
) -> None:
    """Compute total and saturation total precipitable water.

    Args:
        Q: Water-vapor mixing ratio.
        MASS: Layer mass per unit area.
        T: Layer temperature in kelvins.
        PL: Layer-center pressure in pascals.
        ESX: Saturation vapor pressure lookup table.
        TPWI: Output column-integrated water vapor.
        TPWI_star: Output column-integrated saturation water vapor.
    """

    with computation(FORWARD), interval(0, 1):
        TPWI = 0.0
        TPWI_star = 0.0
        qsat, _ = saturation_specific_humidity(T, PL, ESX)
        TPWI = Q * MASS
        TPWI_star = qsat * MASS

    with computation(FORWARD), interval(1, -1):
        qsat, _ = saturation_specific_humidity(T, PL, ESX)
        TPWI = TPWI + Q * MASS
        TPWI_star = TPWI_star + qsat * MASS


def _compute_stochastic_cnv(
    T: FloatField,
    STOCH_CNV: FloatFieldIJ,
) -> None:
    """Compute reproducible stochastic variability for GF convection.

    Args:
        T: Layer temperature in kelvins.
        STOCH_CNV: Output stochastic convection multiplier.
    """

    from __externals__ import STOCHASTIC_CNV, STOCH_BOT, STOCH_TOP, k_end

    with computation(FORWARD), interval(0, 1):
        seedini: FloatFieldIJ = 0.0
        seedcnv: FloatFieldIJ = 0.0

        if STOCHASTIC_CNV:
            seedini = 1000000.0 * (100.0 * T.at(K=k_end) - floor(100.0 * T.at(K=k_end)))
            seedcnv = sqrt(max(min(seedini / 1000000.0, 1.0), 0.0))
            seedcnv = sqrt(1.0 - (1.0 - seedcnv)) * (STOCH_TOP - STOCH_BOT) + STOCH_BOT
        else:
            seedcnv = 1.0

        STOCH_CNV = seedcnv


def _compute_sgs_vvel(
    ZLE0: FloatField,
    W: FloatField,
    BYNCY: FloatField,
    SGS_VVEL_DP: FloatField,
    SGS_VVEL_MD: FloatField,
    SGS_VVEL_SH: FloatField,
) -> None:
    """Compute GF2020's effective subgrid vertical velocities.

    Args:
        ZLE0: Interface height relative to the surface.
        W: Resolved vertical velocity in meters per second.
        BYNCY: Environmental buoyancy in meters per second squared.
        SGS_VVEL_DP: Output deep-plume effective vertical velocity.
        SGS_VVEL_MD: Output congestus-plume effective vertical velocity.
        SGS_VVEL_SH: Output shallow-plume effective vertical velocity.
    """

    with computation(PARALLEL), interval(...):
        dz = ZLE0 - ZLE0[0, 0, -1]
        B = max(BYNCY, 0.0)

        Ldeep = min(1000.0, max(200.0, 2.0 * dz))
        Lmid = min(600.0, max(150.0, 1.5 * dz))
        Lshal = min(300.0, max(75.0, dz))

        SGS_VVEL_DP = max(sqrt(W * W + 2.0 * B * Ldeep), 0.1)
        SGS_VVEL_MD = max(sqrt(W * W + 2.0 * B * Lmid), 0.1)
        SGS_VVEL_SH = max(sqrt(W * W + 2.0 * B * Lshal), 0.1)


def _prepare_area_and_outputs(
    AREA: FloatFieldIJ,
    CNV_FRC: FloatFieldIJ,
    TMP2D: FloatFieldIJ,
    DQLDT_DC: FloatField,
    DQIDT_DC: FloatField,
    DNDCNV: FloatField,
    DNICNV: FloatField,
) -> None:
    """Apply the GF area adjustment and clear fields initialized before GF2020.

    Args:
        AREA: Grid-cell area in square meters.
        CNV_FRC: Diagnosed convective fraction.
        TMP2D: Output area after the GF scale-dependence adjustment.
        DQLDT_DC: Output liquid-water convective tendency, initialized to zero.
        DQIDT_DC: Output ice-water convective tendency, initialized to zero.
        DNDCNV: Output convective droplet number tendency, initialized to zero.
        DNICNV: Output convective ice number tendency, initialized to zero.
    """
    from __externals__ import GF_MIN_AREA

    with computation(PARALLEL), interval(...):
        if GF_MIN_AREA > 0.0:
            if AREA > GF_MIN_AREA:
                TMP2D = GF_MIN_AREA * CNV_FRC + AREA * (1.0 - CNV_FRC)
            else:
                TMP2D = AREA
        elif GF_MIN_AREA < 0.0:
            if AREA > -GF_MIN_AREA:
                TMP2D = AREA * CNV_FRC - GF_MIN_AREA * (1.0 - CNV_FRC)
            else:
                TMP2D = AREA
        else:
            TMP2D = AREA

        DQLDT_DC = 0.0
        DQIDT_DC = 0.0
        DNDCNV = 0.0
        DNICNV = 0.0


class GFPreprocessing(NDSLRuntime):
    """Prepare the fields consumed by the GF2020 interface.

    The arguments intentionally remain explicit and use the Fortran names.  This
    keeps the temporary interface usable while the Python state and GF locals
    are still being designed.
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        GF_MIN_AREA: float = 0.0,
        STOCHASTIC_CNV: bool = False,
        STOCH_TOP: float = 2.5,
        STOCH_BOT: float = 0.75,
    ) -> None:
        """Build the GF preprocessing stencils.

        Args:
            stencil_factory: Factory used to compile NDSL stencils.
            quantity_factory: Factory providing the vertical domain size.
            GF_MIN_AREA: Area scale used by the GF adjustment.
            STOCHASTIC_CNV: Whether stochastic convection is enabled.
            STOCH_TOP: Upper bound for the stochastic multiplier.
            STOCH_BOT: Lower bound for the stochastic multiplier.
        """
        super().__init__(stencil_factory)
        self.GF_MIN_AREA = GF_MIN_AREA
        self.STOCHASTIC_CNV = STOCHASTIC_CNV
        self.STOCH_TOP = STOCH_TOP
        self.STOCH_BOT = STOCH_BOT
        self._stoch_cnv_local = self.make_local(quantity_factory, [I_DIM, J_DIM], Float)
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
        self._compute_stochastic_cnv = stencil_factory.from_dims_halo(
            func=_compute_stochastic_cnv,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "k_end": quantity_factory.sizer.nz,
                "STOCHASTIC_CNV": STOCHASTIC_CNV,
                "STOCH_TOP": STOCH_TOP,
                "STOCH_BOT": STOCH_BOT,
            },
        )
        self._copy_stoch_cnv = stencil_factory.from_dims_halo(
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
            externals={"GF_MIN_AREA": GF_MIN_AREA},
        )

    def __call__(
        self,
        ZLE: FloatField,
        PLE: FloatField,
        T: FloatField,
        OMEGA: FloatField,
        Q: FloatField,
        ESX: GlobalTable_saturation_tables,
        AREA: FloatFieldIJ,
        CNV_FRC: FloatFieldIJ,
        BYNCY: FloatField,
        ZLE0: FloatField,
        PL: FloatField,
        PK: FloatField,
        ZL0: FloatField,
        TH: FloatField,
        MASS: FloatField,
        TMP3D: FloatField,
        TMP2D: FloatFieldIJ,
        SGS_VVEL_DP: FloatField,
        SGS_VVEL_MD: FloatField,
        SGS_VVEL_SH: FloatField,
        DQLDT_DC: FloatField,
        DQIDT_DC: FloatField,
        DNDCNV: FloatField,
        DNICNV: FloatField,
        TPWI: FloatFieldIJ,
        TPWI_star: FloatFieldIJ,
        STOCH_CNV: FloatFieldIJ | None = None,
    ) -> None:
        """Prepare all fields required before the GF2020 interface.

        Args:
            ZLE: Geopotential height at layer interfaces.
            PLE: Pressure at layer interfaces in pascals.
            T: Layer temperature in kelvins.
            OMEGA: Pressure vertical velocity in pascals per second.
            Q: Water-vapor mixing ratio.
            ESX: Saturation vapor pressure lookup table.
            AREA: Grid-cell area in square meters.
            CNV_FRC: Diagnosed convective fraction.
            BYNCY: Environmental buoyancy.
            ZLE0: Interface height relative to the surface.
            PL: Layer-center pressure in pascals.
            PK: Layer-center Exner function.
            ZL0: Layer-center height relative to the surface.
            TH: Potential temperature.
            MASS: Layer mass per unit area.
            TMP3D: Effective vertical velocity.
            TMP2D: Area adjusted for GF scale dependence.
            SGS_VVEL_DP: Deep-plume effective vertical velocity.
            SGS_VVEL_MD: Congestus-plume effective vertical velocity.
            SGS_VVEL_SH: Shallow-plume effective vertical velocity.
            DQLDT_DC: Liquid-water convective tendency.
            DQIDT_DC: Ice-water convective tendency.
            DNDCNV: Convective droplet number tendency.
            DNICNV: Convective ice number tendency.
            TPWI: Column-integrated water vapor.
            TPWI_star: Column-integrated saturation water vapor.
            STOCH_CNV: Optional stochastic convection multiplier output. When it
                is absent, the computed local multiplier is not copied out.
        """
        self._derive_state(
            ZLE=ZLE,
            PLE=PLE,
            T=T,
            ZLE0=ZLE0,
            PL=PL,
            PK=PK,
            ZL0=ZL0,
            TH=TH,
            MASS=MASS,
        )
        self._prepare_area_and_outputs(
            AREA=AREA,
            CNV_FRC=CNV_FRC,
            TMP2D=TMP2D,
            DQLDT_DC=DQLDT_DC,
            DQIDT_DC=DQIDT_DC,
            DNDCNV=DNDCNV,
            DNICNV=DNICNV,
        )
        self._compute_tpwi(
            Q=Q,
            MASS=MASS,
            T=T,
            PL=PL,
            ESX=ESX,
            TPWI=TPWI,
            TPWI_star=TPWI_star,
        )
        self._compute_stochastic_cnv(STOCH_CNV=self._stoch_cnv_local, T=T)
        if STOCH_CNV is not None:
            self._copy_stoch_cnv(input=self._stoch_cnv_local, output=STOCH_CNV)
        self._compute_vertical_velocity(
            OMEGA=OMEGA,
            PL=PL,
            T=T,
            Q=Q,
            TMP3D=TMP3D,
        )
        self._compute_sgs_vvel(
            ZLE0=ZLE0,
            W=TMP3D,
            BYNCY=BYNCY,
            SGS_VVEL_DP=SGS_VVEL_DP,
            SGS_VVEL_MD=SGS_VVEL_MD,
            SGS_VVEL_SH=SGS_VVEL_SH,
        )
