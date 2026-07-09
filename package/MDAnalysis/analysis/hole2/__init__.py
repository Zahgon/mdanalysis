
import warnings

try:
    from mdahole2.analysis.hole import hole, HoleAnalysis
    from mdahole2.analysis import utils, templates
    from mdahole2.analysis.utils import create_vmd_surface
except ImportError:
    wmsg = (
        "Please install the mdahole2 mdakit to use it in MDAnalysis.\n"
        "More details can be found here: "
        "https://www.mdanalysis.org/mdahole2/getting_started.html"
    )
    warnings.warn(wmsg, category=UserWarning)
else:
    wmsg = (
        "Deprecated in version 2.8.0\n"
        "MDAnalysis.analysis.hole2 is deprecated in favour of the "
        "MDAKit madahole2 (https://www.mdanalysis.org/mdahole2/) "
        "and will be removed in MDAnalysis version 3.0.0"
    )
    warnings.warn(wmsg, category=DeprecationWarning)
