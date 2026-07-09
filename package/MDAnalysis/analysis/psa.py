

import warnings

try:
    from pathsimanalysis import (
        get_path_metric_func,
        sqnorm,
        get_msd_matrix,
        reshaper,
        get_coord_axes,
        hausdorff,
        hausdorff_wavg,
        hausdorff_avg,
        hausdorff_neighbors,
        discrete_frechet,
        dist_mat_to_vec,
        Path,
        PSAPair,
        PSAnalysis,
    )
except ImportError:
    wmsg = (
        "Please install the PathSimAnalysis mdakit to use it in MDAnalysis.\n"
        "More details can be found here: "
        "https://www.mdanalysis.org/PathSimAnalysis/getting_started.html"
    )
    warnings.warn(wmsg, category=UserWarning)
else:
    wmsg = (
        "Deprecation in version 2.8.0:\n"
        "MDAnalysis.analysis.psa is deprecated in favour of the MDAKit "
        "PathSimAnalysis (https://github.com/MDAnalysis/PathSimAnalysis) "
        "and will be removed in MDAnalysis version 3.0.0"
    )
    warnings.warn(wmsg, category=DeprecationWarning)
