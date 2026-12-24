"""Translation test for the full GF convection driver."""

from pyMoist.convection.gf.gf import GF
from translate_tests.convection.gf._savepoint_support import GFSavepointSupport


class TranslateGF(GFSavepointSupport):
    """Compare the complete GF driver against its own savepoints."""

    scheme_config_name = "GFCumulusParameterization-Config"

    def compute(self, inputs: dict) -> dict:
        """Run the GF driver from its saved inputs.

        Args:
            inputs: Serialized GF driver inputs.

        Returns:
            Host and derived-workspace fields after the driver call.
        """
        state, gf_locals, tracers, fields = self.make_inputs(inputs)
        driver = GF(self.stencil_factory, self.quantity_factory, self.config, self.tracer_inputs["use_gcc_washout"], self.scheme_config)
        driver._locals = gf_locals
        driver(state, True, tracers)
        self.check_tracers(tracers)
        return {name: fields[name].field[:] for name in self.out_vars}
