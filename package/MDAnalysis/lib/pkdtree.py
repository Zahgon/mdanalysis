
import itertools
import numpy as np
from scipy.spatial import cKDTree

from ._cutil import unique_int_1d
from ._augment import augment_coordinates, undo_augment
from .util import unique_rows

from MDAnalysis.lib.distances import apply_PBC
import numpy.typing as npt
from typing import Optional, ClassVar

__all__ = ["PeriodicKDTree"]


class PeriodicKDTree(object):

    def __init__(
        self, box: Optional[npt.ArrayLike] = None, leafsize: int = 10
    ) -> None:
        """

        Parameters
        ----------
        box : array-like or ``None``, optional, default ``None``
          Simulation cell dimensions in the form of
          :attr:`MDAnalysis.trajectory.timestep.Timestep.dimensions` when
          periodic boundary conditions should be taken into account for
          the calculation of contacts.
        leafsize : int (optional)
          Number of entries in leafs of the KDTree. If you suffer poor
          performance you can play around with this number. Increasing the
          `leafsize` will speed up the construction of the KDTree but
          slow down the search.

        """
        self.leafsize = leafsize
        self.dim = 3  # 3D systems
        self.box = box
        self._built = False
        self.cutoff: Optional[float] = None

    @property
    def pbc(self):
        pass

    def set_coords(
        self, coords: npt.ArrayLike, cutoff: Optional[float] = None
    ) -> None:
        pass

    def search(self, centers: npt.ArrayLike, radius: float) -> npt.NDArray:
        pass

    def get_indices(self) -> npt.NDArray:
        pass

    def search_pairs(self, radius: float) -> npt.NDArray:
        pass

    def search_tree(self, centers: npt.ArrayLike, radius: float) -> np.ndarray:
        pass
