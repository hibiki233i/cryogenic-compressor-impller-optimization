"""Tip-clearance rarefaction correction for the impeller CFX pipeline.

* ``split_tipband`` – exact ``Shroud_TipBand`` separation from a TurboGrid GTM
  (standalone script, runs under the ANSYS bundled Python with h5py);
* ``ccl`` – CCL reader/writer and the Beskok–Karniadakis slip + temperature-jump
  boundary builder / verifier;
* ``tst`` – TurboGrid ``Number Of Shroud Tip Elements`` read/override;
* ``pipeline`` – split → CCL → ``cfx5gtmconv`` → ``cfx5cmds`` readback check.
"""
from .settings import (
    BOUNDARY_MODEL,
    BUNDLED_TEMPLATE,
    DEFAULT_BOUNDARY_MODEL,
    TipSlipOptions,
    case_options,
    turbogrid_template_for_case,
)

__all__ = [
    "BOUNDARY_MODEL",
    "BUNDLED_TEMPLATE",
    "DEFAULT_BOUNDARY_MODEL",
    "TipSlipOptions",
    "case_options",
    "turbogrid_template_for_case",
]
