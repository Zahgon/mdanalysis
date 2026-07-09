from joblib import Parallel, delayed
import numpy as np
from getpass import getuser
from socket import gethostname
from datetime import datetime
from time import sleep
import logging
import warnings

from ...core.universe import Universe

from ..align import rotation_matrix

from .cutils import PureRMSD
from .utils import TriangularMatrix, trm_indices


def conformational_distance_matrix(
    ensemble,
    conf_dist_function,
    select="",
    superimposition_select="",
    n_jobs=1,
    pairwise_align=True,
    weights="mass",
    metadata=True,
    verbose=False,
    max_nbytes=None,
):
    """
    Run the conformational distance matrix calculation.
    args and kwargs are passed to conf_dist_function.

    Parameters
    ----------
    ensemble : Universe object
        Universe object for which the conformational distance matrix will
        be computed.
    conf_dist_function : function object
        Function that fills the matrix with conformational distance
        values. See set_rmsd_matrix_elements for an example.
    select : str, optional
        use this selection for the calculation of conformational distance
    superimposition_select : str, optional
        use atoms from this selection for fitting instead of those of
        `select`
    pairwise_align : bool, optional
        Whether to perform pairwise alignment between conformations.
        Default is True (do the superimposition)
    weights : str/array_like, optional
       weights to be used for fit. Can be either 'mass' or an array_like
    metadata : bool, optional
        Whether to build a metadata dataset for the calculated matrix.
        Default is True.
    n_jobs : int, optional
        Number of cores to be used for parallel calculation
        Default is 1. -1 uses all available cores
    max_nbytes : str, optional
        Threshold on the size of arrays passed to the workers that triggers automated memory mapping in temp_folder (default is None).
        See https://joblib.readthedocs.io/en/latest/generated/joblib.Parallel.html for detailed documentation.
    verbose : bool, optional
        enable verbose output

    Returns
    -------
    conf_dist_matrix : encore.utils.TriangularMatrix object
        Conformational distance matrix in triangular representation.

    """

    framesn = len(
        ensemble.trajectory.timeseries(
            ensemble.select_atoms(select), order="fac"
        )
    )

    if metadata:
        metadata = np.array(
            [
                (
                    gethostname(),
                    getuser(),
                    str(datetime.now()),
                    ensemble.filename,
                    framesn,
                    pairwise_align,
                    select,
                    weights == "mass",
                )
            ],
            dtype=[
                ("host", object),
                ("user", object),
                ("date", object),
                ("topology file", object),
                ("number of frames", int),
                ("pairwise superimposition", bool),
                ("superimposition subset", object),
                ("mass-weighted", bool),
            ],
        )


    rmsd_coordinates = ensemble.trajectory.timeseries(
        ensemble.select_atoms(select), order="fac"
    )

    if pairwise_align:
        if superimposition_select:
            subset_select = superimposition_select
        else:
            subset_select = select

        fitting_coordinates = ensemble.trajectory.timeseries(
            ensemble.select_atoms(subset_select), order="fac"
        )
    else:
        fitting_coordinates = None

    if (
        not isinstance(weights, (list, tuple, np.ndarray))
        and weights == "mass"
    ):
        weights = ensemble.select_atoms(select).masses.astype(np.float64)
        if pairwise_align:
            subset_weights = ensemble.select_atoms(
                subset_select
            ).masses.astype(np.float64)
        else:
            subset_weights = None
    elif weights is None:
        weights = np.ones(
            (
                ensemble.trajectory.timeseries(ensemble.select_atoms(select))[
                    0
                ].shape[0]
            )
        ).astype(np.float64)
        if pairwise_align:
            subset_weights = np.ones((fit_coords[0].shape[0])).astype(
                np.float64
            )
        else:
            subset_weights = None
    else:
        if pairwise_align:
            if len(weights) != 2:
                raise RuntimeError(
                    "used pairwise alignment with custom "
                    "weights. Please provide 2 tuple with "
                    "weights for 'select' and "
                    "'superimposition_select'"
                )
            subset_weights = weights[1]
            weights = weights[0]
        else:
            subset_weights = None

    matsize = framesn * (framesn + 1) // 2
    distmat = np.empty(matsize, np.float64)

    indices = trm_indices((0, 0), (framesn - 1, framesn - 1))
    Parallel(
        n_jobs=n_jobs,
        verbose=verbose,
        require="sharedmem",
        max_nbytes=max_nbytes,
    )(
        delayed(conf_dist_function)(
            np.int64(element),
            rmsd_coordinates,
            distmat,
            weights,
            fitting_coordinates,
            subset_weights,
        )
        for element in indices
    )

    return TriangularMatrix(distmat, metadata=metadata)


def set_rmsd_matrix_elements(
    tasks,
    coords,
    rmsdmat,
    weights,
    fit_coords=None,
    fit_weights=None,
    *args,
    **kwargs,
):
    pass


def get_distance_matrix(
    ensemble,
    select="name CA",
    load_matrix=None,
    save_matrix=None,
    superimpose=True,
    superimposition_subset="name CA",
    weights="mass",
    n_jobs=1,
    max_nbytes=None,
    verbose=False,
    *conf_dist_args,
    **conf_dist_kwargs,
):
    """
    Retrieves or calculates the conformational distance (RMSD)
    matrix. The distance matrix is calculated between all the frames of all
    the :class:`~MDAnalysis.core.universe.Universe` objects given as input.
    The order of the matrix elements depends on the order of the coordinates
    of the ensembles and on the order of the input ensembles themselves,
    therefore the order of the input list is significant.

    The distance matrix can either be calculated from input ensembles or
    loaded from an input numpy binary file.

    Please notice that the .npz file does not contain a bi-dimensional array,
    but a flattened representation that is meant to represent the elements of
    an encore.utils.TriangularMatrix object.


    Parameters
    ----------
    ensemble : Universe
    select : str
        Atom selection string in the MDAnalysis format. Default is "name CA"
    load_matrix : str, optional
        Load similarity/dissimilarity matrix from numpy binary file instead
        of calculating it (default is None). A filename is required.
    save_matrix : bool, optional
        Save calculated matrix as numpy binary file (default is None). A
        filename is required.
    superimpose : bool, optional
        Whether to superimpose structures before calculating distance
        (default is True).
    superimposition_subset : str, optional
        Group for superimposition using MDAnalysis selection syntax
        (default is CA atoms: "name CA")
    weights : str/array_like, optional
        weights to be used for fit. Can be either 'mass' or an array_like
    n_jobs : int, optional
        Maximum number of cores to be used (default is 1). If -1 use all cores.
    max_nbytes : str, optional
        Threshold on the size of arrays passed to the workers that triggers automated memory mapping in temp_folder (default is None).
        See https://joblib.readthedocs.io/en/latest/generated/joblib.Parallel.html for detailed documentation.
    verbose : bool, optional
        print progress

    Returns
    -------

    confdistmatrix : encore.utils.TriangularMatrix
        Conformational distance matrix. .
    """

    if load_matrix:
        logging.info(
            "        Loading similarity matrix from: {0}".format(load_matrix)
        )
        confdistmatrix = TriangularMatrix(
            size=ensemble.trajectory.timeseries(
                ensemble.select_atoms(select), order="fac"
            ).shape[0],
            loadfile=load_matrix,
        )
        logging.info("        Done!")
        for key in confdistmatrix.metadata.dtype.names:
            logging.info(
                "        {0} : {1}".format(
                    key, str(confdistmatrix.metadata[key][0])
                )
            )

        if (
            not confdistmatrix.size
            == ensemble.trajectory.timeseries(
                ensemble.select_atoms(select), order="fac"
            ).shape[0]
        ):
            logging.error(
                "ERROR: The size of the loaded matrix and of the ensemble"
                " do not match"
            )
            return None

    else:

        ensemble.transfer_to_memory()

        if (
            not isinstance(weights, (list, tuple, np.ndarray))
            and weights == "mass"
        ):
            weight_type = "Mass"
        elif weights is None:
            weight_type = "None"
        else:
            weight_type = "Custom"
        logging.info(
            "        Perform pairwise alignment: {0}".format(str(superimpose))
        )
        logging.info(
            "        weighted alignment and RMSD: {0}".format(weight_type)
        )
        if superimpose:
            logging.info(
                "        Atoms subset for alignment: {0}".format(
                    superimposition_subset
                )
            )
        logging.info("    Calculating similarity matrix . . .")

        confdistmatrix = conformational_distance_matrix(
            ensemble,
            conf_dist_function=set_rmsd_matrix_elements,
            select=select,
            pairwise_align=superimpose,
            weights=weights,
            n_jobs=n_jobs,
            max_nbytes=max_nbytes,
            verbose=verbose,
        )

        logging.info("    Done!")

        if save_matrix:
            confdistmatrix.savez(save_matrix)

    return confdistmatrix
