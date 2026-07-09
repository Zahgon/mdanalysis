
import warnings
import numpy as np

from ..lib import distances
from .base import AnalysisBase, ResultsGroup


def nested_array_sum(arrs):
    pass


class InterRDF(AnalysisBase):

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    _analysis_algorithm_is_parallelizable = True

    def __init__(
        self,
        g1,
        g2,
        nbins=75,
        range=(0.0, 15.0),
        norm="rdf",
        exclusion_block=None,
        exclude_same=None,
        backend="serial",
        **kwargs,
    ):
        super(InterRDF, self).__init__(g1.universe.trajectory, **kwargs)
        self.g1 = g1
        self.g2 = g2
        self.norm = str(norm).lower()

        self.rdf_settings = {"bins": nbins, "range": range}
        self._exclusion_block = exclusion_block
        if exclude_same is not None and exclude_same not in [
            "residue",
            "segment",
            "chain",
        ]:
            raise ValueError(
                "The exclude_same argument to InterRDF must be None, 'residue', 'segment' "
                "or 'chain'."
            )
        if exclude_same is not None and exclusion_block is not None:
            raise ValueError(
                "The exclude_same argument to InterRDF cannot be used with exclusion_block."
            )
        name_to_attr = {
            "residue": "resindices",
            "segment": "segindices",
            "chain": "chainIDs",
        }
        self.exclude_same = name_to_attr.get(exclude_same)

        if self.norm not in ["rdf", "density", "none"]:
            raise ValueError(
                f"'{self.norm}' is an invalid norm. "
                "Use 'rdf', 'density' or 'none'."
            )

        self.backend = backend



    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "count": ResultsGroup.ndarray_sum,
                "volume_cum": ResultsGroup.ndarray_sum,
                "bins": ResultsGroup.ndarray_sum,
                "edges": ResultsGroup.ndarray_mean,
            }
        )

    def _conclude(self):
        norm = self.n_frames
        if self.norm in ["rdf", "density"]:
            vols = np.power(self.results.edges, 3)
            norm *= 4 / 3 * np.pi * np.diff(vols)

        if self.norm == "rdf":
            nA = len(self.g1)
            nB = len(self.g2)
            N = nA * nB

            if self._exclusion_block:
                xA, xB = self._exclusion_block
                nblocks = nA / xA
                N -= xA * xB * nblocks

            self.volume_cum = self.results.volume_cum
            box_vol = self.volume_cum / self.n_frames
            norm *= N / box_vol

        self.results.rdf = self.results.count / norm


    @property
    def count(self):
        wmsg = (
            "The `count` attribute was deprecated in MDAnalysis 2.0.0 "
            "and will be removed in MDAnalysis 3.0.0. Please use "
            "`results.bins` instead"
        )
        warnings.warn(wmsg, DeprecationWarning)
        return self.results.count




class InterRDF_s(AnalysisBase):

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    _analysis_algorithm_is_parallelizable = True

    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "count": nested_array_sum,
                "volume_cum": ResultsGroup.ndarray_sum,
                "bins": ResultsGroup.ndarray_mean,
                "edges": ResultsGroup.ndarray_mean,
            }
        )

    def __init__(
        self,
        u,
        ags,
        nbins=75,
        range=(0.0, 15.0),
        norm="rdf",
        density=False,
        backend="serial",
        **kwargs,
    ):
        super(InterRDF_s, self).__init__(
            ags[0][0].universe.trajectory, **kwargs
        )

        warnings.warn(
            "The `u` attribute is superflous and will be removed "
            "in MDAnalysis 3.0.0.",
            DeprecationWarning,
        )

        self.ags = ags
        self.norm = str(norm).lower()
        self.rdf_settings = {"bins": nbins, "range": range}

        if self.norm not in ["rdf", "density", "none"]:
            raise ValueError(
                f"'{self.norm}' is an invalid norm. "
                "Use 'rdf', 'density' or 'none'."
            )

        if density:
            warnings.warn(
                "The `density` attribute was deprecated in "
                "MDAnalysis 2.3.0 and will be removed in "
                "MDAnalysis 3.0.0. Please use `norm=density` "
                "instead.",
                DeprecationWarning,
            )
            self.norm = "density"

        self.backend = backend



    def _conclude(self):
        norm = self.n_frames
        if self.norm in ["rdf", "density"]:
            vols = np.power(self.results.edges, 3)
            norm *= 4 / 3 * np.pi * np.diff(vols)

        if self.norm == "rdf":
            self.volume_cum = self.results.volume_cum
            norm *= 1 / (self.volume_cum / self.n_frames)

        self.results.indices = []
        self.results.rdf = []

        for i, (ag1, ag2) in enumerate(self.ags):
            self.results.indices.append([ag1.indices, ag2.indices])
            self.results.rdf.append(self.results.count[i] / norm)

    def get_cdf(self):
        pass


    @property
    def count(self):
        wmsg = (
            "The `count` attribute was deprecated in MDAnalysis 2.0.0 "
            "and will be removed in MDAnalysis 3.0.0. Please use "
            "`results.bins` instead"
        )
        warnings.warn(wmsg, DeprecationWarning)
        return self.results.count



