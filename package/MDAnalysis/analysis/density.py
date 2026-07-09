

import numpy as np
import sys
import os
import os.path
import errno
import warnings

from gridData import Grid

import MDAnalysis
from MDAnalysis.core import groups
from MDAnalysis.lib.util import (
    fixedwidth_bins,
    iterable,
    asiterable,
    deprecate,
)
from MDAnalysis.lib import NeighborSearch as NS
from MDAnalysis import NoDataError, MissingDataWarning
from .. import units
from ..lib import distances
from MDAnalysis.lib.log import ProgressBar

from .base import AnalysisBase, ResultsGroup

import logging

logger = logging.getLogger("MDAnalysis.analysis.density")


class DensityAnalysis(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return ("serial", "multiprocessing", "dask")

    def __init__(
        self,
        atomgroup,
        delta=1.0,
        metadata=None,
        padding=2.0,
        gridcenter=None,
        xdim=None,
        ydim=None,
        zdim=None,
    ):
        u = atomgroup.universe
        super(DensityAnalysis, self).__init__(u.trajectory)
        self._atomgroup = atomgroup
        self._delta = delta
        self._padding = padding
        self._gridcenter = gridcenter
        self._xdim = xdim
        self._ydim = ydim
        self._zdim = zdim

        coord = self._atomgroup.positions
        if self._gridcenter is not None or any(
            [self._xdim, self._ydim, self._zdim]
        ):
            if self._padding > 0:
                msg = (
                    f"Box padding (currently set at {self._padding}) "
                    f"is not used in user defined grids."
                )
                warnings.warn(msg)
                logger.warning(msg)
            try:
                smin = np.min(coord, axis=0)
                smax = np.max(coord, axis=0)
            except ValueError as err:
                msg = (
                    "No atoms in AtomGroup at input time frame. "
                    "This may be intended; please ensure that "
                    "your grid selection covers the atomic "
                    "positions you wish to capture."
                )
                warnings.warn(msg)
                logger.warning(msg)
                smin = self._gridcenter  # assigns limits to be later -
                smax = self._gridcenter  # overwritten by _set_user_grid
            smin, smax = self._set_user_grid(
                self._gridcenter,
                self._xdim,
                self._ydim,
                self._zdim,
                smin,
                smax,
            )
        else:
            try:
                smin = np.min(coord, axis=0) - self._padding
                smax = np.max(coord, axis=0) + self._padding
            except ValueError as err:
                errmsg = (
                    "No atoms in AtomGroup at input time frame. "
                    "Grid for density could not be automatically"
                    " generated. If this is expected, a user"
                    " defined grid will need to be "
                    "provided instead."
                )
                raise ValueError(errmsg) from err
        BINS = fixedwidth_bins(self._delta, smin, smax)
        arange = np.transpose(np.vstack((BINS["min"], BINS["max"])))
        bins = BINS["Nbins"]
        grid, edges = np.histogramdd(
            np.zeros((1, 3)), bins=bins, range=arange, density=False
        )
        grid *= 0.0
        self.results._grid = grid
        self._edges = edges
        self._arange = arange
        self._bins = bins


    def _conclude(self):
        self.results._grid /= float(self.n_frames)
        density = Density(
            grid=self.results._grid,
            edges=self._edges,
            units={"length": "Angstrom"},
            parameters={"isDensity": False},
        )
        density.make_density()
        self.results.density = density

    def _get_aggregator(self):
        return ResultsGroup(lookup={"_grid": ResultsGroup.ndarray_sum})


    @staticmethod
    def _set_user_grid(gridcenter, xdim, ydim, zdim, smin, smax):
        """Helper function to set the grid dimensions to user defined values

        Parameters
        ----------
        gridcenter : numpy ndarray, float32
                3 element ndarray containing the x, y and z coordinates of the
                grid box center
        xdim : float
                Box edge length in the x dimension
        ydim : float
                Box edge length in the y dimension
        zdim : float
                Box edge length in the y dimension
        smin : numpy ndarray, float32
                Minimum x,y,z coordinates for the input selection
        smax : numpy ndarray, float32
                Maximum x,y,z coordinates for the input selection

        Returns
        -------
        umin : numpy ndarray, float32
                Minimum x,y,z coordinates of the user defined grid
        umax : numpy ndarray, float32
                Maximum x,y,z coordinates of the user defined grid


        .. versionchanged:: 2.0.0
           Now a staticmethod of :class:`DensityAnalysis`.
        """
        if any(x is None for x in [gridcenter, xdim, ydim, zdim]):
            errmsg = "Gridcenter or grid dimensions are not provided"
            raise ValueError(errmsg)
        try:
            gridcenter = np.asarray(gridcenter, dtype=np.float32).reshape(
                3,
            )
        except ValueError as err:
            raise ValueError("Gridcenter must be a 3D coordinate") from err
        try:
            xyzdim = np.array([xdim, ydim, zdim], dtype=np.float32)
        except ValueError as err:
            raise ValueError("xdim, ydim, and zdim must be numbers") from err
        if any(np.isnan(gridcenter)) or any(np.isnan(xyzdim)):
            raise ValueError("Gridcenter or grid dimensions have NaN element")

        umin = gridcenter - xyzdim / 2
        umax = gridcenter + xyzdim / 2

        if any(smin < umin) or any(smax > umax):
            msg = (
                "Atom selection does not fit grid --- "
                "you may want to define a larger box"
            )
            warnings.warn(msg)
            logger.warning(msg)
        return umin, umax



class Density(Grid):

    def __init__(self, *args, **kwargs):
        length_unit = "Angstrom"

        parameters = kwargs.pop("parameters", {})
        if (
            len(args) > 0
            and isinstance(args[0], str)
            or isinstance(kwargs.get("grid", None), str)
        ):
            parameters.setdefault("isDensity", True)
        else:
            parameters.setdefault("isDensity", False)
        units = kwargs.pop("units", {})
        units.setdefault("length", length_unit)
        if parameters["isDensity"]:
            units.setdefault("density", length_unit)
        else:
            units.setdefault("density", None)

        super(Density, self).__init__(*args, **kwargs)

        self.parameters = parameters  # isDensity: set by make_density()
        self.units = units

    def _check_set_unit(self, u):
        pass

    def make_density(self):
        """Convert the grid (a histogram, counts in a cell) to a density (counts/volume).

        This method changes the grid irrevocably.

        For a probability density, manually divide by :meth:`grid.sum`.

        If this is already a density, then a warning is issued and nothing is
        done, so calling `make_density` multiple times does not do any harm.
        """

        if self.parameters["isDensity"]:
            msg = "Running make_density() makes no sense: Grid is already a density. Nothing done."
            logger.warning(msg)
            warnings.warn(msg)
            return

        dedges = [np.diff(edge) for edge in self.edges]
        D = len(self.edges)
        for i in range(D):
            shape = np.ones(D, int)
            shape[i] = len(dedges[i])
            self.grid /= dedges[i].reshape(shape)
        self.parameters["isDensity"] = True
        self.units["density"] = self.units["length"] + "^{-3}"

    def convert_length(self, unit="Angstrom"):
        pass

    def convert_density(self, unit="Angstrom^{-3}"):
        pass

    def __repr__(self):
        if self.parameters["isDensity"]:
            grid_type = "density"
        else:
            grid_type = "histogram"
        return (
            "<Density "
            + grid_type
            + " with "
            + str(self.grid.shape)
            + " bins>"
        )
