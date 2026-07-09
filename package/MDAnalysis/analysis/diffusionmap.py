
import logging
import warnings

import numpy as np

from MDAnalysis.core.universe import Universe
from MDAnalysis.core.groups import AtomGroup, UpdatingAtomGroup
from .rms import rmsd
from .base import AnalysisBase, ResultsGroup

logger = logging.getLogger("MDAnalysis.analysis.diffusionmap")


class DistanceMatrix(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    def __init__(
        self,
        universe,
        select="all",
        metric=rmsd,
        cutoff=1e0 - 5,
        weights=None,
        **kwargs,
    ):
        super(DistanceMatrix, self).__init__(
            universe.universe.trajectory, **kwargs
        )

        if isinstance(universe, UpdatingAtomGroup):
            wmsg = (
                "U must be a static AtomGroup. Parsing an updating AtomGroup "
                "will result in a static AtomGroup with the current frame "
                "atom selection."
            )
            warnings.warn(wmsg)

        self.atoms = universe.select_atoms(select)
        self._metric = metric
        self._cutoff = cutoff
        self._weights = weights
        self._calculated = False




    def _conclude(self):
        pos = np.asarray(
            self.results._positions, dtype=np.float64
        )  # (n_frames, n_atoms, n_dim)
        n = pos.shape[0]

        D = np.zeros((n, n), dtype=np.float64)

        metric = self._metric
        cutoff = self._cutoff
        weights = self._weights

        for i in range(n):
            pi = pos[i]
            for j in range(i + 1, n):
                pj = pos[j]
                d = metric(pi, pj, weights=weights)
                if d > cutoff:
                    D[i, j] = d
                    D[j, i] = d

        self.results.dist_matrix = D
        self._calculated = True

    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "_positions": ResultsGroup.ndarray_vstack,  # Get positions
            }
        )


class DiffusionMap(object):

    def __init__(self, u, epsilon=1, **kwargs):
        """
        Parameters
        -------------
        u : MDAnalysis Universe or AtomGroup or DistanceMatrix object.
            Can be a Universe or AtomGroup, in which case one must supply kwargs for the
            initialization of a DistanceMatrix. Otherwise, this can be a
            DistanceMatrix already initialized. Either way, this will be made
            into a diffusion kernel.
        epsilon : Float
            Specifies the method used for the choice of scale parameter in the
            diffusion map. More information in
            :footcite:p:`Coifman-Lafon,Ferguson2011,Clementi2011`, Default: 1.
        **kwargs
            Parameters to be passed for the initialization of a
            :class:`DistanceMatrix`.
        """
        if isinstance(u, AtomGroup) or isinstance(u, Universe):
            self._dist_matrix = DistanceMatrix(u, **kwargs)
        elif isinstance(u, DistanceMatrix):
            self._dist_matrix = u
        else:
            raise ValueError(
                "U is not a Universe or AtomGroup or DistanceMatrix and"
                " so the DiffusionMap has no data to work with."
            )
        self._epsilon = epsilon

    def run(self, start=None, stop=None, step=None):
        """Create and decompose the diffusion matrix in preparation
        for a diffusion map.

        Parameters
        ----------
        start : int, optional
            start frame of analysis
        stop : int, optional
            stop frame of analysis
        step : int, optional
            number of frames to skip between each analysed frame

        .. versionchanged:: 0.19.0
           Added start/stop/step kwargs
        """
        if not self._dist_matrix._calculated:
            self._dist_matrix.run(start=start, stop=stop, step=step)
        self._n_frames = self._dist_matrix.n_frames
        if self._n_frames > 5000:
            warnings.warn(
                "The distance matrix is very large, and can "
                "be very slow to compute. Consider picking a larger "
                "step size in distance matrix initialization."
            )
        self._scaled_matrix = (
            self._dist_matrix.results.dist_matrix**2 / self._epsilon
        )
        self._kernel = np.exp(-self._scaled_matrix)
        D_inv = np.diag(1 / self._kernel.sum(1))
        self._diff = np.dot(D_inv, self._kernel)
        self._eigenvals, self._eigenvectors = np.linalg.eig(self._diff)
        sort_idx = np.argsort(self._eigenvals)[::-1]
        self.eigenvalues = self._eigenvals[sort_idx]
        self._eigenvectors = self._eigenvectors[sort_idx]
        self._calculated = True
        return self

    def transform(self, n_eigenvectors, time):
        """Embeds a trajectory via the diffusion map

        Parameters
        ---------
        n_eigenvectors : int
            The number of dominant eigenvectors to be used for
            diffusion mapping
        time : float
            Exponent that eigenvalues are raised to for embedding, for large
            values, more dominant eigenvectors determine diffusion distance.
        Return
        ------
        diffusion_space : array (n_frames, n_eigenvectors)
            The diffusion map embedding as defined by :footcite:p:`Ferguson2011`.
        """
        return self._eigenvectors[1 : n_eigenvectors + 1,].T * (
            self.eigenvalues[1 : n_eigenvectors + 1] ** time
        )
