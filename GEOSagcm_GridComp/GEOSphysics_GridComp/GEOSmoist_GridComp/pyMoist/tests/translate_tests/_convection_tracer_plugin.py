"""Connect convection tracer comparisons to the translation harness's subtests.

Translators opt in with ``uses_convection_tracer_subtests`` and use the
temporary ``_convection_tracer_subtests`` attribute for their comparisons.
"""

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Attach subtests to translators that opt in to convection tracer checks.

    Args:
        item: Pytest test item containing the case and subtests fixtures.
    """
    case = item.funcargs.get("case")
    translator = getattr(case, "testobj", None)
    subtests = item.funcargs.get("subtests")
    if not getattr(translator, "uses_convection_tracer_subtests", False) or subtests is None:
        yield
        return

    translator._convection_tracer_subtests = subtests
    try:
        yield
    finally:
        del translator._convection_tracer_subtests
