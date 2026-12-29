from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any, get_args, get_origin

from MAPL_PythonBridge import UserCode, get_MAPLPy
from MAPL_PythonBridge.types import CVoidPointer
from mpi4py import MPI
from ndsl.constants import I_DIM, J_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Bool, Float, Int
from ndsl.quantity.data_dimensions_field import DataDimensionsField
from ndsl.utils import safe_assign_array

from pyMoist.convection.gf import GF
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import (
    GF2020CumulusParameterizationConfig,
    GeneralSchemeTogglesAndNumerics,
    PhysicsAndPlumeTuningCoefficients,
    TriggersMemoryAndMicrophysics,
)
from pyMoist.convection_tracers import (
    CONVECTION_TRACER_DIM,
    SIZE_FOUR_DIM,
    SIZE_THREE_DIM,
    ConvectionTracers,
    FloatField_ConvectionTracers,
    FloatFieldIJ_ConvectionTracers,
    ConvectionTracerMetaDataTable_Float,
    ConvectionTracerMetaDataTable_x4,
)
from pyMoist.fortran import get_NDSL_physics
from pyMoist.fortran.build_helper import StencilBackendCompilerOverride
from pyMoist.fortran.cuda_profiler import TimedCUDAProfiler
from pyMoist.fortran.managed_state import MAPLManagedState
from pyMoist.fortran.memory_factory import MAPLMemoryRepository
from pyMoist.fortran.moist_workarounds import MOIST_WORKAROUNDS
from pyMoist.shared.constants import ICE_FRACTION_POLYNOMIAL, SIGMA_DX, SIGMA_EXP
from pyMoist.state import PhysicsState


def _normalize_int_config_values(config: Any) -> None:
    if not is_dataclass(config):
        return

    for dataclass_field in fields(config):
        annotation = dataclass_field.type
        origin = get_origin(annotation)
        arguments = get_args(annotation)
        value = getattr(config, dataclass_field.name)

        if annotation is Int:
            setattr(config, dataclass_field.name, Int(value))
        elif origin is tuple and arguments and arguments[0] is Int:
            setattr(config, dataclass_field.name, tuple(Int(item) for item in value))


class GF2020Interface(UserCode):
    """MAPL bridge for the Python GF implementation."""

    def __init__(self) -> None:
        self._gf: GF | None = None
        self._managed_state: MAPLManagedState | None = None
        self._managed_tracers: ConvectionTracers | None = None
        self._state: PhysicsState | None = None
        self.config: GFConfig | None = None
        self.scheme_config: GF2020CumulusParameterizationConfig | None = None
        self._first_run = True

    def _make_configs(self, maplpy: Any, mapl_state: CVoidPointer) -> tuple[GFConfig, GF2020CumulusParameterizationConfig]:
        zero_diff_tau = maplpy.get_resource("ZERO_DIFF_TAU:", mapl_state, default=Int(0))
        zero_diff_vgrid = maplpy.get_resource("ZERO_DIFF_VGRID:", mapl_state, default=Int(0))
        zero_diff_hei_edt = maplpy.get_resource("ZERO_DIFF_HEI_EDT:", mapl_state, default=Int(0))
        zero_diff_other = maplpy.get_resource("ZERO_DIFF_OTHER:", mapl_state, default=Int(0))
        zero_diff_entr = maplpy.get_resource("ZERO_DIFF_ENTR:", mapl_state, default=Int(0))
        zero_diff_land = maplpy.get_resource("ZERO_DIFF_LAND:", mapl_state, default=Int(0))
        zero_diff_vvel = maplpy.get_resource("ZERO_DIFF_VVEL:", mapl_state, default=Int(0))
        env_setting = maplpy.get_resource("DSL__GF_ENV_SETTING:", mapl_state, default=Int(1))

        gf = GFConfig(
            DTIME=maplpy.get_resource("DSL__GF2020_DT", mapl_state, default=Float(0.0)),
            NUMBER_OF_TRACERS=Int(0),
            USE_PYMOIST_GF2020=Bool(True),
            USE_GF2020=maplpy.get_resource("USE_GF2020:", mapl_state, default=Int(1)),
            USE_CUP_2M_MOISTURE=Bool(maplpy.get_resource("USE_CUP_2M_MOISTURE:", mapl_state, default=Int(0)) != 0),
            ICE_FRACTION_POLYNOMIAL=maplpy.get_resource("ICE_FRACTION_POLYNOMIAL:", mapl_state, default=ICE_FRACTION_POLYNOMIAL),
            SIGMA_DX=maplpy.get_resource("SIGMA_DX:", mapl_state, default=SIGMA_DX),
            SIGMA_EXP=maplpy.get_resource("SIGMA_EXP:", mapl_state, default=SIGMA_EXP),
            REPORT_GF_NEGATIVES=Bool(maplpy.get_resource("REPORT_GF_NEGATIVES:", mapl_state, default=Int(0)) != 0),
            GF_ENV_SETTING=env_setting,
            ZERO_DIFF_TAU=zero_diff_tau,
            ZERO_DIFF_VGRID=zero_diff_vgrid,
            ZERO_DIFF_HEI_EDT=zero_diff_hei_edt,
            ZERO_DIFF_OTHER=zero_diff_other,
            DEEP=maplpy.get_resource("DEEP:", mapl_state, default=Int(1)),
            SHALLOW=maplpy.get_resource("SHALLOW:", mapl_state, default=Int(0)),
            CONGESTUS=maplpy.get_resource("CONGESTUS:", mapl_state, default=Int(1)),
            CLOSURE_DEEP=maplpy.get_resource("CLOSURE_DEEP:", mapl_state, default=Int(0)),
            CLOSURE_SHALLOW=maplpy.get_resource("CLOSURE_SHALLOW:", mapl_state, default=Int(7)),
            CLOSURE_CONGESTUS=maplpy.get_resource("CLOSURE_CONGESTUS:", mapl_state, default=Int(3)),
            ENTR_DP=maplpy.get_resource("ENTR_DP:", mapl_state, default=Float(0.6e-4 if zero_diff_entr == 0 else 1.0e-4)),
            ENTR_SH=maplpy.get_resource("ENTR_SH:", mapl_state, default=Float(6.0e-4 if zero_diff_entr == 0 else 1.4e-3)),
            ENTR_MD=maplpy.get_resource("ENTR_MD:", mapl_state, default=Float(2.0e-4 if zero_diff_entr == 0 else 9.0e-4)),
            USE_TRACER_TRANSP=maplpy.get_resource("USE_TRACER_TRANSP:", mapl_state, default=Int(1)),
            USE_TRACER_SCAVEN=maplpy.get_resource("USE_TRACER_SCAVEN:", mapl_state, default=Int(1)),
            USE_SCALE_DEP=maplpy.get_resource("USE_SCALE_DEP:", mapl_state, default=Int(1)),
            DICYCLE=maplpy.get_resource("DICYCLE:", mapl_state, default=Int(1)),
            C0_DEEP=maplpy.get_resource("C0_DEEP:", mapl_state, default=Float(2.0e-3)),
            C0_SHAL=maplpy.get_resource("C0_SHAL:", mapl_state, default=Float(0.0)),
            C0_MID=maplpy.get_resource("C0_MID:", mapl_state, default=Float(1.0e-3)),
            C0_ICE_EFF=maplpy.get_resource("C0_ICE_EFF:", mapl_state, default=Float(0.1)),
            QRC_CRIT_OCN_DP=maplpy.get_resource("QRC_CRIT_OCN_DP:", mapl_state, default=Float(3.0e-4)),
            QRC_CRIT_OCN_MD=maplpy.get_resource("QRC_CRIT_OCN_MD:", mapl_state, default=Float(3.0e-4)),
            QRC_CRIT_LND_DP=maplpy.get_resource("QRC_CRIT_LND_DP:", mapl_state, default=Float(3.0e-4)),
            QRC_CRIT_LND_MD=maplpy.get_resource("QRC_CRIT_LND_MD:", mapl_state, default=Float(3.0e-4)),
            C1_DEEP=maplpy.get_resource("C1_DEEP:", mapl_state, default=Float(3.0e-4)),
            C1_SHAL=maplpy.get_resource("C1_SHAL:", mapl_state, default=Float(0.0)),
            C1_MID=maplpy.get_resource("C1_MID:", mapl_state, default=Float(1.5e-4)),
            C1=maplpy.get_resource("C1:", mapl_state, default=Float(0.0)),
            QRC_CRIT=maplpy.get_resource("QRC_CRIT:", mapl_state, default=Float(2.0e-4)),
            GF_MIN_AREA=maplpy.get_resource("GF_MIN_AREA:", mapl_state, default=Float(1.0e6 if zero_diff_tau else 0.0)),
            TAU_DEEP=maplpy.get_resource("TAU_DEEP:", mapl_state, default=Float(5400.0)),
            TAU_MID=maplpy.get_resource("TAU_MID:", mapl_state, default=Float(3600.0)),
            BC_METH=maplpy.get_resource("BC_METH:", mapl_state, default=Int(1 if zero_diff_other == 0 else 0)),
            AVE_LAYER_DP=maplpy.get_resource("AVE_LAYER_DP:", mapl_state, default=Float(80.0 if zero_diff_other == 0 else 50.0)),
            AVE_LAYER_SH=maplpy.get_resource("AVE_LAYER_SH:", mapl_state, default=Float(20.0 if zero_diff_other == 0 else 30.0)),
            AVE_LAYER_MD=maplpy.get_resource("AVE_LAYER_MD:", mapl_state, default=Float(50.0)),
            USE_FLUX_FORM=maplpy.get_resource("USE_FLUX_FORM:", mapl_state, default=Int(1)),
            USE_TRACER_EVAP=maplpy.get_resource("USE_TRACER_EVAP:", mapl_state, default=Int(1)),
            ALP1=maplpy.get_resource("ALP1:", mapl_state, default=Float(1.0)),
            STOCH_TOP=maplpy.get_resource("STOCH_TOP:", mapl_state, default=Float(2.5)),
            STOCH_BOT=maplpy.get_resource("STOCH_BOT:", mapl_state, default=Float(0.75)),
            STOCHASTIC_CNV=Bool(maplpy.get_resource("STOCHASTIC_CNV:", mapl_state, default=Int(0)) != 0),
            USE_FCT=maplpy.get_resource("USE_FCT:", mapl_state, default=Int(0)),
            SCLM_DEEP=maplpy.get_resource("SCLM_DEEP:", mapl_state, default=Float(1.0)),
            FIX_CNV_CLOUD=Bool(maplpy.get_resource("FIX_CNV_CLOUD:", mapl_state, default=Int(0)) != 0),
        )

        general = GeneralSchemeTogglesAndNumerics(
            SH_MD_DP=Bool(maplpy.get_resource("SH_MD_DP:", mapl_state, default=Int(1)) != 0),
            DOWNDRAFT=Bool(maplpy.get_resource("DOWNDRAFT:", mapl_state, default=Int(1)) != 0),
            FIX_NEGATIVES=Bool(maplpy.get_resource("FIX_NEGATIVES:", mapl_state, default=Int(0)) != 0),
            VERT_DISCR=maplpy.get_resource("VERT_DISCR:", mapl_state, default=Int(1 if zero_diff_vgrid == 0 else 0)),
            CLEV_GRID=maplpy.get_resource("CLEV_GRID:", mapl_state, default=Int(1 if zero_diff_vgrid == 0 else 0)),
            SATUR_CALC=maplpy.get_resource("SATUR_CALC:", mapl_state, default=Int(1 if zero_diff_other == 0 else 0)),
            USE_INV_LAYERS=Bool(maplpy.get_resource("USE_INV_LAYERS:", mapl_state, default=Int(zero_diff_other != 0)) != 0),
            USE_SMOOTH_TEND=maplpy.get_resource("USE_SMOOTH_TEND:", mapl_state, default=Int(0)),
            MAX_TQ_TEND=maplpy.get_resource("MAX_TQ_TEND:", mapl_state, default=Float(100.0)),
            OUTPUT_SOUND=maplpy.get_resource("OUTPUT_SOUND:", mapl_state, default=Int(0)),
        )
        physics = PhysicsAndPlumeTuningCoefficients(
            CUM_CAP_MAXS=(
                maplpy.get_resource("CAP_MAXS_DP:", mapl_state, default=Float(150.0)),
                maplpy.get_resource("CAP_MAXS_SH:", mapl_state, default=Float(50.0)),
                maplpy.get_resource("CAP_MAXS_MD:", mapl_state, default=Float(150.0)),
            ),
            CUM_FADJ_MASSFLX=(
                maplpy.get_resource("FADJ_MASSFLX_DP:", mapl_state, default=Float(1.0)),
                maplpy.get_resource("FADJ_MASSFLX_SH:", mapl_state, default=Float(0.5 if zero_diff_tau == 0 else 1.0)),
                maplpy.get_resource("FADJ_MASSFLX_MD:", mapl_state, default=Float(1.0)),
            ),
            CUM_USE_EXCESS=(
                Int(maplpy.get_resource("USE_EXCESS_DP:", mapl_state, default=Int(3 if zero_diff_hei_edt == 0 else 2))),
                Int(maplpy.get_resource("USE_EXCESS_SH:", mapl_state, default=Int(3))),
                Int(maplpy.get_resource("USE_EXCESS_MD:", mapl_state, default=Int(3 if zero_diff_hei_edt == 0 else 2))),
            ),
            CUM_HEI_UPDF_LAND=(
                maplpy.get_resource("HEI_UPDF_LAND_DP:", mapl_state, default=Float(0.4)),
                maplpy.get_resource("HEI_UPDF_LAND_SH:", mapl_state, default=Float(0.2)),
                maplpy.get_resource("HEI_UPDF_LAND_MD:", mapl_state, default=Float(0.4)),
            ),
            CUM_HEI_UPDF_OCEAN=(
                maplpy.get_resource("HEI_UPDF_OCEAN_DP:", mapl_state, default=Float(0.4)),
                maplpy.get_resource("HEI_UPDF_OCEAN_SH:", mapl_state, default=Float(0.2)),
                maplpy.get_resource("HEI_UPDF_OCEAN_MD:", mapl_state, default=Float(0.4)),
            ),
            CUM_HEI_DOWN_LAND=(
                maplpy.get_resource("HEI_DOWN_LAND_DP:", mapl_state, default=Float(0.3)),
                maplpy.get_resource("HEI_DOWN_LAND_SH:", mapl_state, default=Float(0.0)),
                maplpy.get_resource("HEI_DOWN_LAND_MD:", mapl_state, default=Float(0.3)),
            ),
            CUM_HEI_DOWN_OCEAN=(
                maplpy.get_resource("HEI_DOWN_OCEAN_DP:", mapl_state, default=Float(0.6)),
                maplpy.get_resource("HEI_DOWN_OCEAN_SH:", mapl_state, default=Float(0.0)),
                maplpy.get_resource("HEI_DOWN_OCEAN_MD:", mapl_state, default=Float(0.6)),
            ),
            CUM_MIN_EDT_LAND=(
                maplpy.get_resource("MIN_EDT_LAND_DP:", mapl_state, default=Float(0.1)),
                maplpy.get_resource("MIN_EDT_LAND_SH:", mapl_state, default=Float(0.0)),
                maplpy.get_resource("MIN_EDT_LAND_MD:", mapl_state, default=Float(0.1)),
            ),
            CUM_MIN_EDT_OCEAN=(
                maplpy.get_resource("MIN_EDT_OCEAN_DP:", mapl_state, default=Float(0.1)),
                maplpy.get_resource("MIN_EDT_OCEAN_SH:", mapl_state, default=Float(0.0)),
                maplpy.get_resource("MIN_EDT_OCEAN_MD:", mapl_state, default=Float(0.1)),
            ),
            CUM_MAX_EDT_LAND=(
                maplpy.get_resource("MAX_EDT_LAND_DP:", mapl_state, default=Float(0.9)),
                maplpy.get_resource("MAX_EDT_LAND_SH:", mapl_state, default=Float(0.0)),
                maplpy.get_resource("MAX_EDT_LAND_MD:", mapl_state, default=Float(0.9)),
            ),
            CUM_MAX_EDT_OCEAN=(
                maplpy.get_resource("MAX_EDT_OCEAN_DP:", mapl_state, default=Float(0.9)),
                maplpy.get_resource("MAX_EDT_OCEAN_SH:", mapl_state, default=Float(0.0)),
                maplpy.get_resource("MAX_EDT_OCEAN_MD:", mapl_state, default=Float(0.9)),
            ),
            USE_MOMENTUM_TRANSP=Int(maplpy.get_resource("USE_MOMENTUM_TRANSP:", mapl_state, default=Int(1))),
            LAMBAU_DEEP=maplpy.get_resource("LAMBAU_DEEP:", mapl_state, default=Float(0.0)),
            LAMBAU_MID=maplpy.get_resource("LAMBAU_MID:", mapl_state, default=Float(0.0)),
            LAMBAU_SHDN=maplpy.get_resource("LAMBAU_SHDN:", mapl_state, default=Float(2.0)),
            MIN_ENTR_RATE=maplpy.get_resource("MIN_ENTR_RATE:", mapl_state, default=Float(0.1e-4)),
            SGS_W_TIMESCALE=maplpy.get_resource("SGS_W_TIMESCALE:", mapl_state, default=Float(1.0 if zero_diff_tau == 0 else 0.0)),
        )
        print(f"README CUM_USE_EXCESS: {physics.CUM_USE_EXCESS}")
        print(f"README CUM_USE_EXCESS TYPE: {type(physics.CUM_USE_EXCESS[0])}, {type(physics.CUM_USE_EXCESS[1])}, {type(physics.CUM_USE_EXCESS[2])}")
        print(f"README USE_MOMENTUM_TRANSP {physics.USE_MOMENTUM_TRANSP} {type(physics.USE_MOMENTUM_TRANSP)}")
        print(f"README TYPE TEST {type(Int(0))}")

        triggers = TriggersMemoryAndMicrophysics(
            MOIST_TRIGGER=maplpy.get_resource("MOIST_TRIGGER:", mapl_state, default=Int(1 if zero_diff_other == 0 else 0)),
            ADV_TRIGGER=maplpy.get_resource("ADV_TRIGGER:", mapl_state, default=Int(0)),
            AUTOCONV=maplpy.get_resource("AUTOCONV:", mapl_state, default=Int(2)),
            USE_MEMORY=maplpy.get_resource("USE_MEMORY:", mapl_state, default=Int(-1)),
            CONVECTION_TRACER=maplpy.get_resource("CONVECTION_TRACER:", mapl_state, default=Int(0)),
            TAU_OCEA_CP=maplpy.get_resource("TAU_OCEA_CP:", mapl_state, default=Float(21600.0)),
            TAU_LAND_CP=maplpy.get_resource("TAU_LAND_CP:", mapl_state, default=Float(21600.0)),
            APPLY_SUB_MP=maplpy.get_resource("APPLY_SUB_MP:", mapl_state, default=Int(0)),
            USE_REBCB=maplpy.get_resource("USE_REBCB:", mapl_state, default=Int(1)),
            EVAP_FIX=maplpy.get_resource("EVAP_FIX:", mapl_state, default=Int(1)),
            FRAC_MODIS=maplpy.get_resource("FRAC_MODIS:", mapl_state, default=Int(1 if zero_diff_other == 0 else 0)),
            USE_WETBULB=maplpy.get_resource("USE_WETBULB:", mapl_state, default=Int(0)),
            LIGHTNING_DIAG=maplpy.get_resource("LIGHTNING_DIAG:", mapl_state, default=Int(0)),
            OVERSHOOT=maplpy.get_resource("OVERSHOOT:", mapl_state, default=Float(0.0)),
            USE_CLOUD_DISSIPATION=maplpy.get_resource("USE_CLOUD_DISSIPATION:", mapl_state, default=Float(0.0)),
            USE_GUSTINESS=maplpy.get_resource("USE_GUSTINESS:", mapl_state, default=Float(0.0)),
            USE_RANDOM_NUM=maplpy.get_resource("USE_RANDOM_NUM:", mapl_state, default=Float(0.0)),
            DCAPE_THRESHOLD=maplpy.get_resource("DCAPE_THRESHOLD:", mapl_state, default=Float(0.0)),
            BETA_SH=maplpy.get_resource("BETA_SH:", mapl_state, default=Float(2.2)),
            USE_LINEAR_SUBCL_MF=maplpy.get_resource("USE_LINEAR_SUBCL_MF:", mapl_state, default=Int(0)),
            ZERO_DIFF_ENTR=zero_diff_entr,
            ZERO_DIFF_LAND=zero_diff_land,
            ZERO_DIFF_VVEL=zero_diff_vvel,
        )

        scheme_config = GF2020CumulusParameterizationConfig(general=general, physics=physics, triggers=triggers)
        _normalize_int_config_values(gf)
        _normalize_int_config_values(general)
        _normalize_int_config_values(physics)
        _normalize_int_config_values(triggers)
        return gf, scheme_config

    def init(self, mapl_state: CVoidPointer, import_state: CVoidPointer, export_state: CVoidPointer) -> None:
        maplpy = get_MAPLPy()
        ndsl_stack = get_NDSL_physics(mapl_state)
        self.config, self.scheme_config = self._make_configs(maplpy, mapl_state)
        self._state = PhysicsState.empty(ndsl_stack.quantity_factory)
        self._managed_state = MAPLManagedState(self._state, ndsl_stack.interface_type)
        self._ndsl_stack = ndsl_stack

    def run(self, mapl_state: CVoidPointer, import_state: CVoidPointer, export_state: CVoidPointer) -> None:
        return None

    def _first_run_init(self, mapl_state: CVoidPointer, import_state: CVoidPointer, export_state: CVoidPointer, internal_state: CVoidPointer) -> None:
        if not self._first_run:
            return
        self._first_run = False

        ndsl_stack = self._ndsl_stack
        tracer_packet = MOIST_WORKAROUNDS.CNV_Tracers()
        number_of_tracers = int(tracer_packet.Q.shape[-1])
        sizes = ndsl_stack.quantity_factory.sizer.data_dimensions
        for name, size in ((CONVECTION_TRACER_DIM, number_of_tracers), (SIZE_THREE_DIM, 3), (SIZE_FOUR_DIM, 4)):
            if name not in sizes:
                ndsl_stack.quantity_factory.add_data_dimensions({name: size})
            elif sizes[name] != size:
                raise ValueError(f"NDSL data dimension {name}={sizes[name]} does not match GF requirement {size}")

        repositories = {
            "import": MAPLMemoryRepository(import_state, ndsl_stack.quantity_factory),
            "export": MAPLMemoryRepository(export_state, ndsl_stack.quantity_factory),
            "internal": MAPLMemoryRepository(internal_state, ndsl_stack.quantity_factory),
        }
        # Internal moist state.
        self._managed_state.register("mixing_ratio.vapor", "Q", repositories["internal"])
        self._managed_state.register("mixing_ratio.large_scale_liquid", "QLLS", repositories["internal"])
        self._managed_state.register("mixing_ratio.large_scale_ice", "QILS", repositories["internal"])
        self._managed_state.register("mixing_ratio.convective_liquid", "QLCN", repositories["internal"])
        self._managed_state.register("mixing_ratio.convective_ice", "QICN", repositories["internal"])
        self._managed_state.register("cloud_fraction.large_scale", "CLLS", repositories["internal"])
        self._managed_state.register("cloud_fraction.convective", "CLCN", repositories["internal"])
        self._managed_state.register("concentration.liquid", "NACTL", repositories["internal"])
        self._managed_state.register("grid_data.longitude", "DSL__GF2020_LONS", repositories["internal"], dims=[I_DIM, J_DIM])
        self._managed_state.register("grid_data.latitude", "DSL__GF2020_LATS", repositories["internal"], dims=[I_DIM, J_DIM])
        self._managed_state.register("convection_state.gf_state.convection_tracer", "CNV_TR", repositories["internal"])

        # Imported host fields.
        self._managed_state.register_K_interface("atmos.p_interface", "PLE", repositories["import"])
        self._managed_state.register_K_interface("atmos.z_interface", "ZLE", repositories["import"])
        self._managed_state.register("atmos.t", "T", repositories["import"])
        self._managed_state.register("atmos.u", "U", repositories["import"])
        self._managed_state.register("atmos.v", "V", repositories["import"])
        self._managed_state.register("atmos.w", "W", repositories["import"])
        self._managed_state.register("atmos.omega", "OMEGA", repositories["import"])
        self._managed_state.register_K_interface("atmos.scalar_diffusivity_interface", "KH", repositories["import"])
        self._managed_state.register_2D("grid_data.area", "AREA", repositories["import"])
        self._managed_state.register_2D("surface.land_fraction", "FRLAND", repositories["import"])
        self._managed_state.register_2D("surface.sensible_heat_flux", "SH", repositories["import"])
        self._managed_state.register_2D("surface.evaporation", "EVAP", repositories["import"])
        self._managed_state.register_2D("surface.surface_geopotential_height", "PHIS", repositories["import"])
        self._managed_state.register_2D("surface.t_2m", "T2M", repositories["import"])
        self._managed_state.register_2D("surface.specific_humidity_2m", "Q2M", repositories["import"])
        self._managed_state.register_2D("surface.t", "TA", repositories["import"])
        self._managed_state.register_2D("surface.specific_humidity", "QA", repositories["import"])
        self._managed_state.register_2D("boundary_layer.boundary_layer_level_for_uw_shallow_conv", "KPBL_SC", repositories["import"])
        self._managed_state.register_K_interface("dynamics_input.p_interface", "PLE_DYN_IN", repositories["import"])
        self._managed_state.register("dynamics_input.t", "T_DYN_IN", repositories["import"])
        self._managed_state.register("dynamics_input.u", "U_DYN_IN", repositories["import"])
        self._managed_state.register("dynamics_input.v", "V_DYN_IN", repositories["import"])
        self._managed_state.register("dynamics_input.vapor", "QV_DYN_IN", repositories["import"])
        self._managed_state.register("forcing.dt_dt_shortwave", "RADSW", repositories["import"])
        self._managed_state.register("forcing.dt_dt_longwave", "RADLW", repositories["import"])
        self._managed_state.register("forcing.vapor_boundary_layer", "DQDT_BL", repositories["import"])
        self._managed_state.register("forcing.dt_dt_boundary_layer", "DTDT_BL", repositories["import"])
        self._managed_state.register("forcing.dt_dt_dynamics", "DTDTDYN", repositories["import"])
        self._managed_state.register("forcing.vapor_dynamics", "DQVDTDYN", repositories["import"])

        # Allocated and connected host fields.
        self._managed_state.register_2D("grid_data.convection_fraction", "CNV_FRC", repositories["export"], alloc=True)
        self._managed_state.register_2D("grid_data.surface_type", "SRF_TYPE", repositories["export"], alloc=True)
        self._managed_state.register("atmos.buoyancy", "BYNCY", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.u", "DUDT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.v", "DVDT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.t", "DTDT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.vapor", "DQVDT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.liquid", "DQLDT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.ice", "DQIDT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.droplet_number", "DNDCNV", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.ice_number", "DNICNV", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_tendencies.cloud_fraction", "DQADT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.cloud_base_mass_flux", "CNV_MF0", repositories["export"], alloc=True)
        self._managed_state.register_K_interface("convection_state.deep_cloud.updraft_mass_flux", "UMF_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.detrained_mass_flux", "MFD_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.condensate_source", "CNV_DQCDT", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.precipitation_generated", "CNV_PRC3", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.updraft_fraction", "CNV_UPDF", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.omega_updraft", "CNV_CVW", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.condensate", "CNV_QC", repositories["export"], alloc=True)
        self._managed_state.register_K_interface("convection_state.deep_cloud.total_water_flux", "WQT_DC", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_cloud.ice_fraction", "CNV_FICE", repositories["export"])
        self._managed_state.register_2D("convection_state.deep_cloud.water_path", "CCWP", repositories["export"])
        self._managed_state.register("convection_state.deep_precipitation.rain_source", "DQRC", repositories["export"])
        self._managed_state.register("convection_state.deep_fill_tendencies.vapor", "DQVDT_FILL_DC", repositories["export"])
        self._managed_state.register("convection_state.deep_fill_tendencies.large_scale_liquid", "DQLLSDT_FILL_DC", repositories["export"])
        self._managed_state.register("convection_state.deep_fill_tendencies.convective_liquid", "DQLCNDT_FILL_DC", repositories["export"])
        self._managed_state.register("convection_state.deep_fill_tendencies.large_scale_ice", "DQILSDT_FILL_DC", repositories["export"])
        self._managed_state.register("convection_state.deep_fill_tendencies.convective_ice", "DQICNDT_FILL_DC", repositories["export"])
        self._managed_state.register_2D("convection_state.deep_precipitation.surface_rate", "CNPCPRATE", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_precipitation.evaporation", "REV_CN", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.deep_precipitation.sublimation", "RSU_CN", repositories["export"], alloc=True)
        self._managed_state.register_K_interface("convection_state.deep_precipitation.liquid_flux", "PFL_CN", repositories["export"], alloc=True)
        self._managed_state.register_K_interface("convection_state.deep_precipitation.ice_flux", "PFI_CN", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.p_cloud_top_deep", "CNV_TOPP_DP", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.p_cloud_top_mid", "CNV_TOPP_MD", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.p_cloud_top_shallow", "CNV_TOPP_SH", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.updraft_mass_flux_deep", "MUPDP", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.updraft_mass_flux_mid", "MUPMD", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.updraft_mass_flux_shallow", "MUPSH", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.downdraft_mass_flux_deep", "MDNDP", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.cloud_base_mass_flux_deep", "MFDP", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.cloud_base_mass_flux_mid", "MFMD", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.cloud_base_mass_flux_shallow", "MFSH", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.convection_code_deep", "ERRDP", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.convection_code_mid", "ERRMD", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.convection_code_shallow", "ERRSH", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.entrainment_deep", "ENTR_DP", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.entrainment_mid", "ENTR_MD", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.entrainment_shallow", "ENTR_SH", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.w_subgrid_deep", "SGS_VVEL_DP", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.w_subgrid_mid", "SGS_VVEL_MD", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.w_subgrid_shallow", "SGS_VVEL_SH", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.sigma_deep", "SIGMA_DEEP", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.plume.sigma_mid", "SIGMA_MID", repositories["export"], alloc=True)
        self._managed_state.register("convection_state.gf_state.plume.entrainment_parameter", "ENTLAM", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.work_function_0", "AA0", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.work_function_1", "AA1", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.work_function_2", "AA2", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.work_function_3", "AA3", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.work_function_boundary_layer", "AA1_BL", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.work_function_inhibition", "AA1_CIN", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.timescale_boundary_layer", "TAU_BL", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.timescale_deep", "TAU_DP", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.timescale_mid", "TAU_MD", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.precipitable_water", "TPWI", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.saturation_precipitable_water", "TPWI_star", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.lightning_density", "LFR_GF", repositories["export"], alloc=True)
        self._managed_state.register_2D("convection_state.gf_state.closure.stochastic_multiplier", "STOCH_CNV", repositories["export"])
        self.config.NUMBER_OF_TRACERS = Int(number_of_tracers)

        tracers = ConvectionTracers.empty(
            ndsl_stack.quantity_factory,
            data_dimensions={CONVECTION_TRACER_DIM: number_of_tracers, SIZE_THREE_DIM: 3, SIZE_FOUR_DIM: 4},
        )
        safe_assign_array(tracers.tracers.field[:], tracer_packet.Q)
        safe_assign_array(tracers.fscav.field[:], tracer_packet.fscav)
        safe_assign_array(tracers.vect_hcts.field[:], tracer_packet.Vect_Hcts)
        safe_assign_array(tracers.use_gcc_washout.field[:], tracer_packet.use_gcc_washout)

        with StencilBackendCompilerOverride(MPI.COMM_WORLD, ndsl_stack.stencil_factory.config.dace_config):
            self._gf = GF(
                stencil_factory=ndsl_stack.stencil_factory,
                quantity_factory=ndsl_stack.quantity_factory,
                config=self.config,
                use_gcc_washout=tracers.use_gcc_washout,
                cumulus_parameterization_config=self.scheme_config,
            )
        self._managed_tracers = tracers

    def run_with_internal(
        self,
        mapl_state: CVoidPointer,
        import_state: CVoidPointer,
        export_state: CVoidPointer,
        internal_state: CVoidPointer,
    ) -> None:
        self._first_run_init(mapl_state, import_state, export_state, internal_state)

        tracer_packet = MOIST_WORKAROUNDS.CNV_Tracers()
        with TimedCUDAProfiler("GF2020 state transfer", {}):
            self._managed_state.fortran_to_ndsl()
            safe_assign_array(self._managed_tracers.tracers.field[:], tracer_packet.Q)
            safe_assign_array(self._managed_tracers.fscav.field[:], tracer_packet.fscav)
            safe_assign_array(self._managed_tracers.vect_hcts.field[:], tracer_packet.Vect_Hcts)
            safe_assign_array(self._managed_tracers.use_gcc_washout.field[:], tracer_packet.use_gcc_washout)

        with TimedCUDAProfiler("GF2020", {}):
            self._gf(self._state, True, self._managed_tracers)

        with TimedCUDAProfiler("GF2020 state copy-back", {}):
            safe_assign_array(tracer_packet.Q, self._managed_tracers.tracers.field[:])
            self._managed_state.ndsl_to_fortran()

    def finalize(self, mapl_state: CVoidPointer, import_state: CVoidPointer, export_state: CVoidPointer) -> None:
        pass


CODE = GF2020Interface()
