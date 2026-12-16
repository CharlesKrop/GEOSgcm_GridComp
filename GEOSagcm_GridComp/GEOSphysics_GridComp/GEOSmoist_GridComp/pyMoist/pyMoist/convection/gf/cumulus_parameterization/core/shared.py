"""Shared plume-section operations to be translated.

Fortran reuses ``cup_env`` and ``cup_env_clev`` in the environmental,
closure, and environmental-feedback sections; ``get_cloud_bc`` and
``get_buoyancy`` across triggering, updraft, closure, and feedback;
``cup_minimi`` and ``get_zu_zd_pdf`` across updraft and downdraft;
``cup_up_aa0`` across closure and feedback; ``cup_up_cape`` across feedback
and grid-scale diagnostics; and ``fct1d3`` and ``tridiag`` in environmental
and chemistry transport. Their Python implementations belong here when
their interfaces and stencil boundaries are established.
"""
