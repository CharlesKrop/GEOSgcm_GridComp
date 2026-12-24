"""State and configuration helpers for GF savepoint translation tests."""

import dataclasses
from contextlib import nullcontext
from operator import attrgetter
from typing import get_args

import numpy as np
from f90nml import Namelist

from ndsl import Quantity, State, StencilFactory
from ndsl.stencils.testing.grid import Grid
from ndsl.stencils.testing.savepoint import DataLoader
from ndsl.stencils.testing.translate import TranslateFortranData2Py
from ndsl.testing.comparison import MultiModalFloatMetric
from ndsl.utils import safe_assign_array

from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import CumulusParameterizationConfig
from pyMoist.convection.gf.locals import GFLocals
from pyMoist.convection_tracers import (
    CONVECTION_TRACER_DIM,
    SIZE_FOUR_DIM,
    SIZE_THREE_DIM,
    ConvectionTracers,
)
from pyMoist.state import PhysicsState


STATE_FIELDS = {
    "T": "atmos.t",
    "U": "atmos.u",
    "V": "atmos.v",
    "Q": "mixing_ratio.vapor",
    "QLCN": "mixing_ratio.convective_liquid",
    "QLLS": "mixing_ratio.large_scale_liquid",
    "QICN": "mixing_ratio.convective_ice",
    "QILS": "mixing_ratio.large_scale_ice",
    "CLCN": "cloud_fraction.convective",
    "CLLS": "cloud_fraction.large_scale",
    "NACTL": "concentration.liquid",
    "OMEGA": "atmos.omega",
    "W": "atmos.w",
    "BYNCY": "atmos.buoyancy",
    "PLE": "atmos.p_interface",
    "ZLE": "atmos.z_interface",
    "AREA": "grid_data.area",
    "FRLAND": "surface.land_fraction",
    "CNV_FRC": "grid_data.convection_fraction",
    "SRF_TYPE": "grid_data.surface_type",
    "LONS": "grid_data.longitude",
    "LATS": "grid_data.latitude",
    "T2M": "surface.t_2m",
    "Q2M": "surface.specific_humidity_2m",
    "TA": "surface.t",
    "QA": "surface.specific_humidity",
    "SH": "surface.sensible_heat_flux",
    "EVAP": "surface.evaporation",
    "PHIS": "surface.surface_geopotential_height",
    "KH": "atmos.scalar_diffusivity_interface",
    "KPBL": "boundary_layer.boundary_layer_level_for_uw_shallow_conv",
    "TPWI": "convection_state.gf_state.closure.precipitable_water",
    "TPWI_star": "convection_state.gf_state.closure.saturation_precipitable_water",
    "CNV_TR": "convection_state.gf_state.convection_tracer",
    "U_DYN_IN": "dynamics_input.u",
    "V_DYN_IN": "dynamics_input.v",
    "T_DYN_IN": "dynamics_input.t",
    "QV_DYN_IN": "dynamics_input.vapor",
    "PLE_DYN_IN": "dynamics_input.p_interface",
    "DTDTDYN": "forcing.dt_dt_dynamics",
    "DQVDTDYN": "forcing.vapor_dynamics",
    "DTDT_BL": "forcing.dt_dt_boundary_layer",
    "DQDT_BL": "forcing.vapor_boundary_layer",
    "RADSW": "forcing.dt_dt_shortwave",
    "RADLW": "forcing.dt_dt_longwave",
    "DTDT_DC": "convection_state.deep_tendencies.t",
    "DUDT_DC": "convection_state.deep_tendencies.u",
    "DVDT_DC": "convection_state.deep_tendencies.v",
    "DQVDT_DC": "convection_state.deep_tendencies.vapor",
    "DQLDT_DC": "convection_state.deep_tendencies.liquid",
    "DQIDT_DC": "convection_state.deep_tendencies.ice",
    "DNDCNV": "convection_state.deep_tendencies.droplet_number",
    "DNICNV": "convection_state.deep_tendencies.ice_number",
    "DQADT_DC": "convection_state.deep_tendencies.cloud_fraction",
    "CNPCPRATE": "convection_state.deep_precipitation.surface_rate",
    "PFI_CN": "convection_state.deep_precipitation.ice_flux",
    "PFL_CN": "convection_state.deep_precipitation.liquid_flux",
    "RSU_CN": "convection_state.deep_precipitation.sublimation",
    "REV_CN": "convection_state.deep_precipitation.evaporation",
    "CCWP": "convection_state.deep_cloud.water_path",
    "CNV_MF0": "convection_state.deep_cloud.cloud_base_mass_flux",
    "CNV_PRC3": "convection_state.deep_cloud.precipitation_generated",
    "MFD_DC": "convection_state.deep_cloud.detrained_mass_flux",
    "CNV_DQCDT": "convection_state.deep_cloud.condensate_source",
    "UMF_DC": "convection_state.deep_cloud.updraft_mass_flux",
    "CNV_UPDF": "convection_state.deep_cloud.updraft_fraction",
    "CNV_CVW": "convection_state.deep_cloud.omega_updraft",
    "CNV_QC": "convection_state.deep_cloud.condensate",
    "WQT_DC": "convection_state.deep_cloud.total_water_flux",
}
STATE_FIELDS.update(
    {
        name: f"convection_state.gf_state.closure.{field}"
        for name, field in {
            "AA0": "work_function_0",
            "AA1": "work_function_1",
            "AA2": "work_function_2",
            "AA3": "work_function_3",
            "AA1_BL": "work_function_boundary_layer",
            "AA1_CIN": "work_function_inhibition",
            "TAU_BL": "timescale_boundary_layer",
            "TAU_DP": "timescale_deep",
            "TAU_MD": "timescale_mid",
            "LFR_GF": "lightning_density",
        }.items()
    }
)
STATE_FIELDS.update(
    {
        name: f"convection_state.gf_state.plume.{field}"
        for name, field in {
            "SIGMA_DEEP": "sigma_deep",
            "SIGMA_MID": "sigma_mid",
            "CNV_TOPP_DP": "p_cloud_top_deep",
            "CNV_TOPP_SH": "p_cloud_top_shallow",
            "CNV_TOPP_MD": "p_cloud_top_mid",
            "MFDP": "cloud_base_mass_flux_deep",
            "MFSH": "cloud_base_mass_flux_shallow",
            "MFMD": "cloud_base_mass_flux_mid",
            "ERRDP": "convection_code_deep",
            "ERRSH": "convection_code_shallow",
            "ERRMD": "convection_code_mid",
            "SGS_VVEL_DP": "w_subgrid_deep",
            "SGS_VVEL_SH": "w_subgrid_shallow",
            "SGS_VVEL_MD": "w_subgrid_mid",
            "ENTR_DP": "entrainment_deep",
            "ENTR_SH": "entrainment_shallow",
            "ENTR_MD": "entrainment_mid",
            "MUPDP": "updraft_mass_flux_deep",
            "MUPSH": "updraft_mass_flux_shallow",
            "MUPMD": "updraft_mass_flux_mid",
            "MDNDP": "downdraft_mass_flux_deep",
            "ENTLAM": "entrainment_parameter",
        }.items()
    }
)
LOCAL_FIELDS = {
    "ZLE0": "edge_height_above_surface",
    "ZL0": "layer_height_above_surface",
    "PL": "p",
    "PK": "p_kappa",
    "TH": "th",
    "MASS": "mass",
    "TMP3D": "w",
    "TMP2D": "adjusted_area",
    "SEEDCNV": "stochastic_multiplier",
    "REVSU": "evaporation_sublimation",
    "PRFIL": "precipitation_flux",
}
def clear_unmapped_optional_fields(state: State, mapped: set[int]) -> None:
    """Disable optional host exports absent from this savepoint.

    Args:
        state: Scientific state tree to inspect.
        mapped: Identities of quantities populated from reference inputs.
    """
    for field in dataclasses.fields(state):
        value = getattr(state, field.name)
        if isinstance(value, State):
            clear_unmapped_optional_fields(value, mapped)
        elif isinstance(value, Quantity) and None.__class__ in get_args(field.type) and id(value) not in mapped:
            setattr(state, field.name, None)


class GFSavepointSupport(TranslateFortranData2Py):
    """Provide reference loading and state allocation without running either test."""

    input_names = list(STATE_FIELDS) + list(LOCAL_FIELDS)
    output_names = input_names
    scheme_config_name: str
    uses_convection_tracer_subtests = True

    def __init__(self, grid: Grid, namelist: Namelist, stencil_factory: StencilFactory) -> None:
        """Declare the recorded field contract.

        Args:
            grid: Reference grid and quantity factory.
            namelist: Harness namelist, unused for MAPL resource savepoints.
            stencil_factory: Backend stencil factory.
        """
        super().__init__(grid, stencil_factory)
        self.quantity_factory = grid.quantity_factory
        self.in_vars["data_vars"] = {name: {} for name in self.input_names}
        self.out_vars = {name: {} for name in self.output_names}

    def extra_data_load(self, data_loader: DataLoader) -> None:
        """Load resource and chemistry savepoints aligned with the current call.

        Args:
            data_loader: Rank/call-specific reference loader.
        """
        resources = data_loader.load("GF", "-Config")
        scheme = data_loader.load(self.scheme_config_name, use_dynamic_i_call=True)
        self.tracer_inputs = data_loader.load("GF_ConvectionTracers", "-In", use_dynamic_i_call=True)
        self.tracer_outputs = data_loader.load("GF_ConvectionTracers", "-Out", use_dynamic_i_call=True)
        resources = dict(resources)
        resources.update(
            DTIME=resources["GF_DT"],
            NUMBER_OF_TRACERS=self.tracer_inputs["tracers"].shape[0],
        )
        for index, plume in enumerate(("DEEP", "SHALLOW", "CONGESTUS")):
            suffix = ("DP", "SH", "MD")[index]
            resources[plume] = resources["ICUMULUS_GF"][index]
            resources[f"CLOSURE_{plume}"] = resources["CLOSURE_CHOICE"][index]
            resources[f"ENTR_{suffix}"] = resources["CUM_ENTR_RATE"][index]
            resources[f"AVE_LAYER_{suffix}"] = resources["CUM_AVE_LAYER"][index]
        self.config = GFConfig(**{field.name: field.type(resources[field.name]) for field in dataclasses.fields(GFConfig)})
        self.scheme_config = CumulusParameterizationConfig(
            **{
                group.name: group.type(
                    **{
                        field.name: tuple(scheme[field.name]) if isinstance(scheme[field.name], np.ndarray) else field.type(scheme[field.name])
                        for field in dataclasses.fields(group.type)
                        if field.init
                    }
                )
                for group in dataclasses.fields(CumulusParameterizationConfig)
            }
        )
        for group in dataclasses.fields(self.scheme_config):
            values = getattr(self.scheme_config, group.name)
            for field in dataclasses.fields(values):
                if not field.init:
                    saved_name = {"MIN_TRACER": "MINTRACER", "SMALLER_QV": "SMALLERQV"}.get(field.name, field.name)
                    np.testing.assert_equal(getattr(values, field.name), scheme[saved_name], err_msg=f"Fixed GF2020 constant {saved_name}")

    def make_state_inputs(self, inputs: dict) -> tuple[PhysicsState, ConvectionTracers, dict[str, Quantity]]:
        """Populate host and tracer state from serialized inputs.

        Args:
            inputs: Current phase's serialized fields.

        Returns:
            Host state, tracer state and named host quantities.
        """
        tracer_dimensions = {CONVECTION_TRACER_DIM: int(self.config.NUMBER_OF_TRACERS), SIZE_FOUR_DIM: 4, SIZE_THREE_DIM: 3}
        for name, size in tracer_dimensions.items():
            if name in self.quantity_factory.sizer.data_dimensions:
                assert self.quantity_factory.sizer.data_dimensions[name] == size
            else:
                self.quantity_factory.add_data_dimensions({name: size})
        state = PhysicsState.full(self.quantity_factory, np.nan)
        tracers = ConvectionTracers.zeros(self.quantity_factory, data_dimensions=tracer_dimensions)
        fields = {name: attrgetter(path)(state) for name, path in STATE_FIELDS.items() if name in inputs}
        mapped = {id(quantity) for quantity in fields.values()}
        clear_unmapped_optional_fields(state, mapped)
        for name, quantity in fields.items():
            safe_assign_array(quantity.field[:], inputs[name])
        for name, values in self.tracer_inputs.items():
            if name == "tracers":
                values = np.moveaxis(values, 0, -1)
            safe_assign_array(getattr(tracers, name).field[:], values)
        return state, tracers, fields

    def make_inputs(self, inputs: dict) -> tuple[PhysicsState, GFLocals, ConvectionTracers, dict[str, Quantity]]:
        """Populate host, tracer and saved GF workspace inputs.

        Args:
            inputs: Current phase's serialized fields.

        Returns:
            Host state, external GF workspace, tracer state and named quantities.
        """
        state, tracers, fields = self.make_state_inputs(inputs)
        gf_locals = GFLocals.make_as_state(self.quantity_factory)
        for name, path in LOCAL_FIELDS.items():
            if name in inputs:
                quantity = getattr(gf_locals, path)
                safe_assign_array(quantity.field[:], inputs[name])
                fields[name] = quantity
        return state, gf_locals, tracers, fields

    def check_tracers(self, tracers: ConvectionTracers) -> None:
        """Compare metadata exactly and tracers with the unmodified harness metric.

        Args:
            tracers: Computed host-order tracer state and off-grid metadata.
        """
        subtests = getattr(self, "_convection_tracer_subtests", None)
        for name, reference in self.tracer_outputs.items():
            with subtests.test(varname=f"ConvectionTracers.{name}") if subtests is not None else nullcontext():
                computed = getattr(tracers, name).field[:]
                initial = self.tracer_inputs[name]
                if name != "tracers":
                    np.testing.assert_array_equal(computed, reference, err_msg=f"ConvectionTracers.{name}")
                    continue
                computed = np.moveaxis(computed, -1, 0)
                metric = MultiModalFloatMetric(
                    input_values=initial,
                    reference_values=reference,
                    computed_values=computed,
                    absolute_eps_override=self.mmr_absolute_eps,
                    relative_fraction_override=self.mmr_relative_fraction,
                    ulp_override=self.mmr_ulp,
                )
                assert metric.check, f"ConvectionTracers.{name}: {metric}"
