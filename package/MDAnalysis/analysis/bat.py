import logging
import warnings

import numpy as np
import copy

import MDAnalysis as mda
from .base import AnalysisBase, ResultsGroup

from MDAnalysis.lib.distances import calc_bonds, calc_angles, calc_dihedrals
from MDAnalysis.lib.mdamath import make_whole

from ..due import due, Doi

logger = logging.getLogger(__name__)


def _sort_atoms_by_mass(atoms, reverse=False):
    r"""Sorts a list of atoms by mass and then by index

    The atom index is used as a tiebreaker so that the ordering is reproducible.

    Parameters
    ----------
    ag_o : list of Atoms
        List to sort
    reverse : bool
        Atoms will be in descending order

    Returns
    -------
    ag_n : list of Atoms
        Sorted list
    """
    return sorted(atoms, key=lambda a: (a.mass, a.index), reverse=reverse)


def _find_torsions(root, atoms):
    """Constructs a list of torsion angles

    Parameters
    ----------
    root : AtomGroup
        First three atoms in the coordinate system
    atoms : AtomGroup
        Atoms that are allowed to be part of the torsion angle

    Returns
    -------
    torsions : list of AtomGroup
        list of AtomGroup objects that define torsion angles
    """
    torsions = []
    selected_atoms = list(root)
    while len(selected_atoms) < len(atoms):
        torsionAdded = False
        for a1 in selected_atoms:
            a0_list = _sort_atoms_by_mass(
                a
                for a in a1.bonded_atoms
                if (a in atoms) and (a not in selected_atoms)
            )
            for a0 in a0_list:
                a2_list = _sort_atoms_by_mass(
                    a
                    for a in a1.bonded_atoms
                    if (a != a0)
                    and len(a.bonded_atoms) > 1
                    and (a in atoms)
                    and (a in selected_atoms)
                )
                for a2 in a2_list:
                    a3_list = _sort_atoms_by_mass(
                        a
                        for a in a2.bonded_atoms
                        if (a != a1) and (a in atoms) and (a in selected_atoms)
                    )
                    for a3 in a3_list:
                        torsions.append(mda.AtomGroup([a0, a1, a2, a3]))
                        selected_atoms.append(a0)
                        torsionAdded = True
                        break  # out of the a3 loop
                    break  # out of the a2 loop
        if torsionAdded is False:
            print("Selected atoms:")
            print([a.index + 1 for a in selected_atoms])
            print("Torsions found:")
            print([list(t.indices + 1) for t in torsions])
            raise ValueError("Additional torsions not found.")
    return torsions


class BAT(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    @due.dcite(
        Doi("10.1002/jcc.26036"),
        description="Bond-Angle-Torsions Coordinate Transformation",
        path="MDAnalysis.analysis.bat.BAT",
    )
    def __init__(self, ag, initial_atom=None, filename=None, **kwargs):
        r"""Parameters
        ----------
        ag : AtomGroup or Universe
            Group of atoms for which the BAT coordinates are calculated.
            `ag` must have a bonds attribute.
            If unavailable, bonds may be guessed using
            :meth:`AtomGroup.guess_bonds <MDAnalysis.core.groups.AtomGroup.guess_bonds>`.
            `ag` must only include one molecule.
            If a trajectory is associated with the atoms, then the computation
            iterates over the trajectory.
        initial_atom : :class:`Atom <MDAnalysis.core.groups.Atom>`
            The atom whose Cartesian coordinates define the translation
            of the molecule. If not specified, the heaviest terminal atom
            will be selected.
        filename : str
            Name of a numpy binary file containing a saved bat array.
            If filename is not ``None``, the data will be loaded from this file
            instead of being recalculated using the run() method.

        Raises
        ------
        AttributeError
            If `ag` does not contain a bonds attribute
        ValueError
            If `ag` contains more than one molecule

        """
        super(BAT, self).__init__(ag.universe.trajectory, **kwargs)
        self._ag = ag

        if not hasattr(self._ag, "bonds"):
            raise AttributeError("AtomGroup has no attribute bonds")
        if len(self._ag.fragments) > 1:
            raise ValueError("AtomGroup has more than one molecule")

        terminal_atoms = _sort_atoms_by_mass(
            [a for a in self._ag.atoms if len(a.bonds) == 1], reverse=True
        )
        if initial_atom is None:
            initial_atom = terminal_atoms[0]
        elif not initial_atom in terminal_atoms:
            raise ValueError("Initial atom is not a terminal atom")
        second_atom = initial_atom.bonded_atoms[0]
        if self._ag.n_atoms != 3:
            third_atom = _sort_atoms_by_mass(
                [
                    a
                    for a in second_atom.bonded_atoms
                    if (a in self._ag)
                    and (a != initial_atom)
                    and (a not in terminal_atoms)
                ],
                reverse=True,
            )[0]
        else:
            third_atom = _sort_atoms_by_mass(
                [
                    a
                    for a in second_atom.bonded_atoms
                    if (a in self._ag) and (a != initial_atom)
                ],
                reverse=True,
            )[0]
        self._root = mda.AtomGroup([initial_atom, second_atom, third_atom])

        self._torsions = _find_torsions(self._root, self._ag)

        self._root_XYZ_inds = [
            (self._ag.indices == a.index).nonzero()[0][0] for a in self._root
        ]
        self._torsion_XYZ_inds = [
            [(self._ag.indices == a.index).nonzero()[0][0] for a in t]
            for t in self._torsions
        ]

        prior_atoms = [sorted([a1, a2]) for (a0, a1, a2, a3) in self._torsions]
        self._primary_torsion_indices = [
            prior_atoms.index(prior_atoms[n]) for n in range(len(prior_atoms))
        ]
        self._unique_primary_torsion_indices = list(
            set(self._primary_torsion_indices)
        )

        self._ag1 = mda.AtomGroup([ag[0] for ag in self._torsions])
        self._ag2 = mda.AtomGroup([ag[1] for ag in self._torsions])
        self._ag3 = mda.AtomGroup([ag[2] for ag in self._torsions])
        self._ag4 = mda.AtomGroup([ag[3] for ag in self._torsions])

        if filename is not None:
            self.load(filename)



    def load(self, filename, start=None, stop=None, step=None):
        """Loads the bat trajectory from a file in numpy binary format

        Parameters
        ----------
        filename : str
            name of numpy binary file
        start : int, optional
            start frame of analysis
        stop : int, optional
            stop frame of analysis
        step : int, optional
            number of frames to skip between each analysed frame

        See Also
        --------
        save: Saves the bat trajectory in a file in numpy binary format
        """
        logger.info("Choosing frames")
        self._setup_frames(self._trajectory, start, stop, step)

        logger.info("Loading file")
        self.results.bat = np.load(filename)

        if self.results.bat.shape != (self.n_frames, 3 * self._ag.n_atoms):
            errmsg = (
                "Dimensions of array in loaded file, "
                f"({self.results.bat.shape[0]},"
                f"{self.results.bat.shape[1]}), differ from required "
                f"dimensions of ({self.n_frames, 3*self._ag.n_atoms})"
            )
            raise ValueError(errmsg)
        if (self.results.bat[0, :3] != self._root[0].position).any():
            raise ValueError(
                "Position of initial atom in file "
                + "inconsistent with current trajectory in starting frame."
            )
        return self

    def save(self, filename):
        pass

    def Cartesian(self, bat_frame):
        pass

    @property
    def atoms(self):
        """The atomgroup for which BAT are computed (read-only property)"""
        return self._ag

    def _get_aggregator(self):
        return ResultsGroup(lookup={"bat": ResultsGroup.ndarray_vstack})
