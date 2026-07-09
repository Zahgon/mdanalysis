
import itertools
import logging
import warnings

import numpy as np

from .base import AnalysisBase, ResultsGroup


from MDAnalysis.analysis.base import Results

logger = logging.getLogger("MDAnalysis.analysis.GNM")




def generate_grid(positions, cutoff):
    pass


def neighbour_generator(positions, cutoff):
    pass


def order_list(w):
    pass


class GNMAnalysis(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return ("serial", "multiprocessing", "dask")

    def __init__(
        self,
        universe,
        select="protein and name CA",
        cutoff=7.0,
        ReportVector=None,
        Bonus_groups=None,
    ):
        super(GNMAnalysis, self).__init__(universe.trajectory)
        self.u = universe
        self.select = select
        self.cutoff = cutoff
        self.results = Results()
        self.results.eigenvalues = []
        self.results.eigenvectors = []
        self._timesteps = None  # time for each frame
        self.ReportVector = ReportVector
        self.Bonus_groups = (
            [self.u.select_atoms(item) for item in Bonus_groups]
            if Bonus_groups
            else []
        )
        self.ca = self.u.select_atoms(self.select)

    def _generate_output(
        self, w, v, outputobject, ReportVector=None, counter=0
    ):
        pass

    def generate_kirchoff(self):
        pass


    def _conclude(self):
        self.results.times = self.times
        self.results.eigenvalues = np.asarray(self.results.eigenvalues)
        self.results.eigenvectors = np.asarray(self.results.eigenvectors)

    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "eigenvectors": ResultsGroup.ndarray_hstack,
                "eigenvalues": ResultsGroup.ndarray_hstack,
                "times": ResultsGroup.ndarray_hstack,
            }
        )


class closeContactGNMAnalysis(GNMAnalysis):

    def __init__(
        self,
        universe,
        select="protein",
        cutoff=4.5,
        ReportVector=None,
        weights="size",
    ):
        super(closeContactGNMAnalysis, self).__init__(
            universe, select, cutoff, ReportVector
        )
        self.weights = weights

