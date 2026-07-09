import warnings

with warnings.catch_warnings():
    warnings.simplefilter("always", DeprecationWarning)
    wmsg = (
        "This module was moved to "
        "MDAnalysis.analysis.hydrogenbonds.hbond_autocorrel; "
        "hbonds.hbond_autocorrel will be removed in 3.0.0."
    )
    warnings.warn(wmsg, category=DeprecationWarning)

from MDAnalysis.lib.util import deprecate

from ..hydrogenbonds import hbond_autocorrel


find_hydrogen_donors = deprecate(
    hbond_autocorrel.find_hydrogen_donors,
    release="2.0.0",
    remove="3.0.0",
    message="The function was moved to "
    "MDAnalysis.analysis.hbonds.hbond_autocorrel.",
)

HydrogenBondAutoCorrel = deprecate(
    hbond_autocorrel.HydrogenBondAutoCorrel,
    release="2.0.0",
    remove="3.0.0",
    message="The class was moved to "
    "MDAnalysis.analysis.hbonds.hbond_autocorrel.",
)
