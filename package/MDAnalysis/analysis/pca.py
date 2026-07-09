
import warnings

import numpy as np
import scipy.integrate
from tqdm.auto import tqdm

from MDAnalysis import Universe
from MDAnalysis.analysis.align import _fit_to
from MDAnalysis.lib.log import ProgressBar

from ..lib import util
from ..due import due, Doi
from .base import AnalysisBase


class PCA(AnalysisBase):

    _analysis_algorithm_is_parallelizable = False

    def __init__(
        self,
        universe,
        select="all",
        align=False,
        mean=None,
        n_components=None,
        **kwargs,
    ):
        super(PCA, self).__init__(universe.trajectory, **kwargs)
        self._u = universe

        self.align = align

        self._calculated = False
        self._n_components = n_components
        self._select = select
        self._mean = mean



    def _conclude(self):
        self.cov /= self.n_frames - 1
        e_vals, e_vects = np.linalg.eig(self.cov)
        sort_idx = np.argsort(e_vals)[::-1]
        self._variance = e_vals[sort_idx]
        self._p_components = e_vects[:, sort_idx]
        self._calculated = True
        self.n_components = self._n_components






    def transform(
        self,
        atomgroup,
        n_components=None,
        start=None,
        stop=None,
        step=None,
        verbose=False,
    ):
        """Apply the dimensionality reduction on a trajectory

        Parameters
        ----------
        atomgroup : AtomGroup or Universe
            The AtomGroup or Universe containing atoms to be PCA transformed.
        n_components : int, optional
            The number of components to be projected onto. The default
            ``None`` maps onto all components.
        start : int, optional
            The frame to start on for the PCA transform. The default
            ``None`` becomes 0, the first frame index.
        stop : int, optional
            Frame index to stop PCA transform. The default ``None`` becomes
            the total number of frames in the trajectory.
            Iteration stops *before* this frame number, which means that the
            trajectory would be read until the end.
        step : int, optional
            Include every `step` frames in the PCA transform. If set to
            ``None`` (the default) then every frame is analyzed (i.e., same as
            ``step=1``).
        verbose : bool, optional
            ``verbose = True`` option displays a progress bar for the
            iterations of transform. ``verbose = False`` disables the
            progress bar, just returns the pca_space array when the
            calculations are finished.

        Returns
        -------
        pca_space : array, shape (n_frames, n_components)


        .. versionchanged:: 0.19.0
           Transform now requires that :meth:`run` has been called before,
           otherwise a :exc:`ValueError` is raised.
        .. versionchanged:: 2.8.0
           Transform now has shows a tqdm progressbar, which can be toggled
           on with ``verbose = True``, or off with ``verbose = False``
        """
        if not self._calculated:
            raise ValueError("Call run() on the PCA before using transform")

        if isinstance(atomgroup, Universe):
            atomgroup = atomgroup.atoms

        if self._n_atoms != atomgroup.n_atoms:
            raise ValueError(
                "PCA has been fit for"
                "{} atoms. Your atomgroup"
                "has {} atoms".format(self._n_atoms, atomgroup.n_atoms)
            )
        if not (self._atoms.types == atomgroup.types).all():
            warnings.warn("Atom types do not match with types used to fit PCA")

        traj = atomgroup.universe.trajectory
        start, stop, step = traj.check_slice_indices(start, stop, step)
        n_frames = len(range(start, stop, step))

        dim = (
            n_components
            if n_components is not None
            else self.results.p_components.shape[1]
        )

        dot = np.zeros((n_frames, dim))

        for i, ts in tqdm(
            enumerate(traj[start:stop:step]),
            disable=not verbose,
            total=len(traj[start:stop:step]),
        ):

            xyz = atomgroup.positions.ravel() - self._xmean
            dot[i] = np.dot(xyz, self._p_components[:, :dim])

        return dot

    def project_single_frame(self, components=None, group=None, anchor=None):
        pass

    @due.dcite(
        Doi("10.1002/(SICI)1097-0134(19990901)36:4<419::AID-PROT5>3.0.CO;2-U"),
        Doi("10.1529/biophysj.104.052449"),
        description="RMSIP",
        path="MDAnalysis.analysis.pca",
    )
    def rmsip(self, other, n_components=None):
        pass

    @due.dcite(
        Doi("10.1016/j.str.2007.12.011"),
        description="Cumulative overlap",
        path="MDAnalysis.analysis.pca",
    )
    def cumulative_overlap(self, other, i=0, n_components=None):
        pass


def cosine_content(pca_space, i):
    pass


@due.dcite(
    Doi("10.1002/(SICI)1097-0134(19990901)36:4<419::AID-PROT5>3.0.CO;2-U"),
    Doi("10.1529/biophysj.104.052449"),
    description="RMSIP",
    path="MDAnalysis.analysis.pca",
)
def rmsip(a, b, n_components=None):
    pass


@due.dcite(
    Doi("10.1016/j.str.2007.12.011"),
    description="Cumulative overlap",
    path="MDAnalysis.analysis.pca",
)
def cumulative_overlap(a, b, i=0, n_components=None):
    pass
