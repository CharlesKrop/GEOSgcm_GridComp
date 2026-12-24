"""Translation test for the full GF convection driver."""

from translate_tests.convection.gf._savepoint_support import STATE_FIELDS, GFSavepointSupport

from pyMoist.convection.gf.gf import GF


class TranslateGF(GFSavepointSupport):
    """Compare the complete GF driver against its own savepoints."""

    scheme_config_name = "GFCumulusParameterization-Config"
    input_names = list(STATE_FIELDS)
    output_names = input_names

    def compute(self, inputs: dict) -> dict:
        """Run the GF driver from its saved inputs.

        Args:
            inputs: Serialized GF driver inputs.

        Returns:
            Host state fields after the driver call.
        """
        state, tracers, fields = self.make_state_inputs(inputs)
        gf = GF(self.stencil_factory, self.quantity_factory, self.config, tracers.use_gcc_washout, self.scheme_config)
        gf(state, True, tracers)
        self.check_tracers(tracers)
        return {name: fields[name].field[:] for name in self.out_vars}
