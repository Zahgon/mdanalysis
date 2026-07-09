
import numpy as np
import scipy.optimize
import warnings
import logging

from .. import NoDataError
from ..core.groups import requires, AtomGroup
from ..lib.distances import calc_bonds
from .base import AnalysisBase, ResultsGroup

logger = logging.getLogger(__name__)


@requires("bonds")
def sort_backbone(backbone):
    pass


class PersistenceLength(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return ("serial", "multiprocessing", "dask")

    def __init__(self, atomgroups, **kwargs):
        super(PersistenceLength, self).__init__(
            atomgroups[0].universe.trajectory, **kwargs
        )
        self._atomgroups = atomgroups

        lens = [len(ag) for ag in atomgroups]
        chainlength = len(atomgroups[0])
        if not all(l == chainlength for l in lens):
            raise ValueError("Not all AtomGroups were the same size")
        self.chainlength = chainlength



    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "raw_bond_autocorr": ResultsGroup.ndarray_sum,
            }
        )




    def _conclude(self):
        norm = np.linspace(self.chainlength - 1, 1, self.chainlength - 1)
        norm *= len(self._atomgroups) * self._trajectory.n_frames
        self.results.bond_autocorrelation = (
            self.results.raw_bond_autocorr / norm
        )
        self._calc_bond_length()
        self._perform_fit()

    def _calc_bond_length(self):
        """calculate average bond length"""
        bs = []
        for ag in self._atomgroups:
            pos = ag.positions
            b = calc_bonds(pos[:-1], pos[1:]).mean()
            bs.append(b)
        self.results.lb = np.mean(bs)

    def _perform_fit(self):
        """Fit the results to an exponential decay"""
        try:
            self.results.bond_autocorrelation
        except AttributeError:
            raise NoDataError("Use the run method first") from None
        self.results.x = self.results.lb * np.arange(
            len(self.results.bond_autocorrelation)
        )

        self.results.lp = fit_exponential_decay(
            self.results.x, self.results.bond_autocorrelation
        )

        self.results.fit = np.exp(-self.results.x / self.results.lp)

    def plot(self, ax=None):
        pass


def fit_exponential_decay(x, y):
    r"""Fit a function to an exponential decay

    .. math::  y = \exp\left(- \frac{x}{a}\right)

    Parameters
    ----------
    x, y : array_like
      The two arrays of data

    Returns
    -------
    a : float
      The coefficient *a* for this decay

    Notes
    -----
    This function assumes that data starts at 1.0 and decays to 0.0

    """


    a = scipy.optimize.curve_fit(expfunc, x, y)[0][0]

    return a
