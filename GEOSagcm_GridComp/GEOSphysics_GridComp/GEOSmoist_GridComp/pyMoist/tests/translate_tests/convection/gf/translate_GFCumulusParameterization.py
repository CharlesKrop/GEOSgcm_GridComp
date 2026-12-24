"""Translation test for the complete GF cumulus parameterization."""

from pyMoist.convection.gf.cumulus_parameterization import CumulusParameterization
from translate_tests.convection.gf._savepoint_support import GFSavepointSupport, LOCAL_FIELDS, STATE_FIELDS


class TranslateGFCumulusParameterization(GFSavepointSupport):
    """Compare the cumulus phase directly against its own savepoints."""

    scheme_config_name = "GFCumulusParameterization-Config"
    input_names = [
        name
        for name in (*STATE_FIELDS, *LOCAL_FIELDS)
        if name not in {"W", "ZLE", "DQADT_DC", "PFI_CN", "PFL_CN", "RSU_CN", "REV_CN", "CCWP"}
    ]
    output_names = input_names

    def compute(self, inputs: dict) -> dict:
        """Execute cumulus with the saved GF workspace and host state.

        Args:
            inputs: Serialized cumulus phase inputs.

        Returns:
            Computed host and workspace fields at the cumulus phase boundary.
        """
        state, gf_locals, tracers, fields = self.make_inputs(inputs)
        parameterization = CumulusParameterization(
            self.stencil_factory, self.quantity_factory, self.config, self.tracer_inputs["use_gcc_washout"], self.scheme_config
        )
        parameterization(state, gf_locals, tracers)
        self.check_tracers(tracers)
        return {name: fields[name].field[:] for name in self.out_vars}
