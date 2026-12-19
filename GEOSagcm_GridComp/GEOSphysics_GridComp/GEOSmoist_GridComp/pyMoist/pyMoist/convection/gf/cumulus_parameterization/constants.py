"""Fixed parameters used by the GF2020 cumulus parameterization."""

from ndsl.dsl.typing import Float


# Plume dimensions and indices.
NUMBER_OF_PLUMES = 3
# Fortran plume identifiers converted to zero-based indices.
DEEP = 0
SHALLOW = 1
MID = 2

# GF physical and numerical parameters.
CP = Float(1004.0)  # J K-1 kg-1
XLV = Float(2.5e6)  # J kg-1
XLF = Float(0.333e6)  # J kg-1
MAX_QSAT = Float(0.5)  # kg kg-1
