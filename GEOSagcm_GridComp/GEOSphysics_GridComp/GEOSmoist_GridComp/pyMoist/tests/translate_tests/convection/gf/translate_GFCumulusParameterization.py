"""Translation test for the complete GF cumulus parameterization."""

from translate_tests.convection.gf._savepoint_support import LOCAL_FIELDS, STATE_FIELDS, GFSavepointSupport

from pyMoist.convection.gf.cumulus_parameterization import GF2020CumulusParameterization


class TranslateGFCumulusParameterization(GFSavepointSupport):
    """Compare the cumulus phase directly against its own savepoints."""

    scheme_config_name = "GFCumulusParameterization-Config"
    input_names = [name for name in (*STATE_FIELDS, *LOCAL_FIELDS) if name not in {"W", "ZLE", "DQADT_DC", "PFI_CN", "PFL_CN", "RSU_CN", "REV_CN", "CCWP"}]
    output_names = input_names

    def compute(self, inputs: dict) -> dict:
        """Execute cumulus with the saved GF workspace and host state.

        Args:
            inputs: Serialized cumulus phase inputs.

        Returns:
            Computed host and workspace fields at the cumulus phase boundary.
        """
        state, gf_locals, tracers, fields = self.make_inputs(inputs)
        parameterization = GF2020CumulusParameterization(self.stencil_factory, self.quantity_factory, self.config, tracers.use_gcc_washout, self.scheme_config)
        parameterization(
            state,
            tracers,
            gf_adjusted_area=gf_locals.adjusted_area,
            gf_edge_height_above_surface=gf_locals.edge_height_above_surface,
            gf_evaporation_sublimation=gf_locals.evaporation_sublimation,
            gf_layer_height_above_surface=gf_locals.layer_height_above_surface,
            gf_mass=gf_locals.mass,
            gf_p=gf_locals.p,
            gf_precipitation_flux=gf_locals.precipitation_flux,
            gf_stochastic_multiplier=gf_locals.stochastic_multiplier,
        )
        self.check_tracers(tracers)
        return {name: fields[name].field[:] for name in self.out_vars}
