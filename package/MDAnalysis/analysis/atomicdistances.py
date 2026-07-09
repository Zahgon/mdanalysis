


import numpy as np

from MDAnalysis.lib.distances import calc_bonds
from MDAnalysis.analysis.results import Results

import logging
from .base import AnalysisBase, ResultsGroup

logger = logging.getLogger("MDAnalysis.analysis.atomicdistances")


class AtomicDistances(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    def __init__(self, ag1, ag2, pbc=True, **kwargs):
        if ag1.atoms.n_atoms != ag2.atoms.n_atoms:
            raise ValueError(
                "AtomGroups do not " "have the same number of atoms"
            )
        elif ag1.universe.trajectory != ag2.universe.trajectory:
            raise ValueError("AtomGroups are not " "from the same trajectory")

        super(AtomicDistances, self).__init__(
            ag1.universe.trajectory, **kwargs
        )

        self._ag1 = ag1
        self._ag2 = ag2
        self._pbc = pbc



    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "distances": ResultsGroup.ndarray_vstack,  # Get distances
            }
        )
