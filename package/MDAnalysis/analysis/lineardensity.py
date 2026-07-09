import os.path as path

import numpy as np
import warnings

from MDAnalysis.analysis.base import AnalysisBase, Results
from MDAnalysis.units import constants
from MDAnalysis.lib.util import deprecate
from MDAnalysis.analysis.results import ResultsGroup


class Results(Results):

    _deprecation_dict = {
        "pos": "mass_density",
        "pos_std": "mass_density_stddev",
        "char": "charge_density",
        "char_std": "charge_density_stddev",
    }

    def _deprecation_warning(self, key):
        warnings.warn(
            f"`{key}` is deprecated and will be removed in version 3.0.0. "
            f"Please use `{self._deprecation_dict[key]}` instead.",
            DeprecationWarning,
        )

    def __getitem__(self, key):
        if key in self._deprecation_dict.keys():
            self._deprecation_warning(key)
            return super(Results, self).__getitem__(
                self._deprecation_dict[key]
            )
        return super(Results, self).__getitem__(key)

    def __getattr__(self, attr):
        if attr in self._deprecation_dict.keys():
            self._deprecation_warning(attr)
            attr = self._deprecation_dict[attr]
        return super(Results, self).__getattr__(attr)


class LinearDensity(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    def __init__(self, select, grouping="atoms", binsize=0.25, **kwargs):
        super(LinearDensity, self).__init__(
            select.universe.trajectory, **kwargs
        )
        self._ags = [select]
        self._universe = select.universe

        self.binsize = binsize

        self.grouping = grouping

        self.results["x"] = Results(dim=0)
        self.results["y"] = Results(dim=1)
        self.results["z"] = Results(dim=2)

        self.dimensions = self._universe.dimensions[:3]
        self.volume = np.prod(self.dimensions)
        bins = (self.dimensions // self.binsize).astype(int)

        self.nbins = bins.max()
        slices_vol = self.volume / bins

        self.keys = [
            "mass_density",
            "mass_density_stddev",
            "charge_density",
            "charge_density_stddev",
        ]

        for dim in self.results:
            idx = self.results[dim]["dim"]
            self.results[dim]["slice_volume"] = slices_vol[idx]
            for key in self.keys:
                self.results[dim][key] = np.zeros(self.nbins)

        if self.grouping == "atoms":
            self.masses = self._ags[0].masses
            self.charges = self._ags[0].charges

        elif self.grouping in ["residues", "segments", "fragments"]:
            self.masses = self._ags[0].total_mass(compound=self.grouping)
            self.charges = self._ags[0].total_charge(compound=self.grouping)

        else:
            raise AttributeError(
                f"{self.grouping} is not a valid value for grouping."
            )


    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "x": self._custom_aggregator,
                "y": self._custom_aggregator,
                "z": self._custom_aggregator,
            }
        )


    def _conclude(self):
        avogadro = constants["N_Avogadro"]  # unit: mol^{-1}
        volume_conversion = 1e-24  # unit: A^3/cm^3
        k = avogadro * volume_conversion

        for dim in ["x", "y", "z"]:
            for key in [
                "mass_density",
                "mass_density_stddev",
                "charge_density",
                "charge_density_stddev",
            ]:
                self.results[dim][key] /= self.n_frames
            radicand_mass = self.results[dim][
                "mass_density_stddev"
            ] - np.square(self.results[dim]["mass_density"])
            radicand_mass[radicand_mass < 0] = 0
            self.results[dim]["mass_density_stddev"] = np.sqrt(radicand_mass)

            radicand_charge = self.results[dim][
                "charge_density_stddev"
            ] - np.square(self.results[dim]["charge_density"])
            radicand_charge[radicand_charge < 0] = 0
            self.results[dim]["charge_density_stddev"] = np.sqrt(
                radicand_charge
            )

        for dim in ["x", "y", "z"]:
            norm = k * self.results[dim]["slice_volume"]
            for key in self.keys:
                self.results[dim][key] /= norm

    @deprecate(
        release="2.2.0",
        remove="3.0.0",
        message="It will be replaced by a :meth:`_reduce` "
        "method in the future",
    )
    def _add_other_results(self, other):
        pass
