
import numpy as np
from MDAnalysis.lib.distances import capped_distance
from MDAnalysis.lib.util import unique_int_1d
from MDAnalysis.core.groups import AtomGroup, SegmentGroup, ResidueGroup
import numpy.typing as npt
from typing import Optional, Union, List


class AtomNeighborSearch(object):

    def __init__(
        self, atom_group: AtomGroup, box: Optional[npt.ArrayLike] = None
    ) -> None:
        """

        Parameters
        ----------
        atom_list : AtomGroup
          list of atoms
        box : array-like or ``None``, optional, default ``None``
          Simulation cell dimensions in the form of
          :attr:`MDAnalysis.trajectory.timestep.Timestep.dimensions` when
          periodic boundary conditions should be taken into account for
          the calculation of contacts.
        """
        self.atom_group = atom_group
        self._u = atom_group.universe
        self._box = box

    def search(
        self, atoms: AtomGroup, radius: float, level: str = "A"
    ) -> Optional[Union[AtomGroup, ResidueGroup, SegmentGroup]]:
        pass

    def _index2level(
        self, indices: List[int], level: str
    ) -> Union[AtomGroup, ResidueGroup, SegmentGroup]:
        pass
