import numpy as np
import matplotlib.pyplot as plt

import warnings

import MDAnalysis as mda
from MDAnalysis.analysis.base import AnalysisBase, ResultsGroup
from MDAnalysis.lib.distances import calc_dihedrals
from MDAnalysis.analysis.data.filenames import Rama_ref, Janin_ref


class Dihedral(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    def __init__(self, atomgroups, **kwargs):
        """Parameters
        ----------
        atomgroups : list[AtomGroup]
            a list of :class:`~MDAnalysis.core.groups.AtomGroup` for which
            the dihedral angles are calculated

        Raises
        ------
        ValueError
            If any atomgroups do not contain 4 atoms

        """
        super(Dihedral, self).__init__(
            atomgroups[0].universe.trajectory, **kwargs
        )
        self.atomgroups = atomgroups

        if any([len(ag) != 4 for ag in atomgroups]):
            raise ValueError("All AtomGroups must contain 4 atoms")

        self.ag1 = mda.AtomGroup([ag[0] for ag in atomgroups])
        self.ag2 = mda.AtomGroup([ag[1] for ag in atomgroups])
        self.ag3 = mda.AtomGroup([ag[2] for ag in atomgroups])
        self.ag4 = mda.AtomGroup([ag[3] for ag in atomgroups])


    def _get_aggregator(self):
        return ResultsGroup(lookup={"angles": ResultsGroup.ndarray_vstack})


    def _conclude(self):
        self.results.angles = np.rad2deg(np.array(self.results.angles))

    @property
    def angles(self):
        wmsg = (
            "The `angle` attribute was deprecated in MDAnalysis 2.0.0 "
            "and will be removed in MDAnalysis 3.0.0. Please use "
            "`results.angles` instead"
        )
        warnings.warn(wmsg, DeprecationWarning)
        return self.results.angles


class Ramachandran(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    def __init__(
        self,
        atomgroup,
        c_name="C",
        n_name="N",
        ca_name="CA",
        check_protein=True,
        **kwargs,
    ):
        super(Ramachandran, self).__init__(
            atomgroup.universe.trajectory, **kwargs
        )
        self.atomgroup = atomgroup
        residues = self.atomgroup.residues

        if check_protein:
            protein = self.atomgroup.universe.select_atoms("protein").residues

            if not residues.issubset(protein):
                raise ValueError(
                    "Found atoms outside of protein. Only atoms "
                    "inside of a 'protein' selection can be used to "
                    "calculate dihedrals."
                )
            elif not residues.isdisjoint(protein[[0, -1]]):
                warnings.warn(
                    "Cannot determine phi and psi angles for the first "
                    "or last residues"
                )
                residues = residues.difference(protein[[0, -1]])

        prev = residues._get_prev_residues_by_resid()
        nxt = residues._get_next_residues_by_resid()
        keep = np.array([r is not None for r in prev])
        keep = keep & np.array([r is not None for r in nxt])

        if not np.all(keep):
            warnings.warn(
                "Some residues in selection do not have "
                "phi or psi selections"
            )
        prev = sum(prev[keep])
        nxt = sum(nxt[keep])
        residues = residues[keep]

        keep_prev = [sum(r.atoms.names == c_name) == 1 for r in prev]
        rnames = [n_name, c_name, ca_name]
        keep_res = [
            all(sum(r.atoms.names == n) == 1 for n in rnames) for r in residues
        ]
        keep_next = [sum(r.atoms.names == n_name) == 1 for r in nxt]

        keep = np.array(keep_prev) & np.array(keep_res) & np.array(keep_next)
        prev = prev[keep]
        res = residues[keep]
        nxt = nxt[keep]

        rnames = res.atoms.names
        self.ag1 = prev.atoms[prev.atoms.names == c_name]
        self.ag2 = res.atoms[rnames == n_name]
        self.ag3 = res.atoms[rnames == ca_name]
        self.ag4 = res.atoms[rnames == c_name]
        self.ag5 = nxt.atoms[nxt.atoms.names == n_name]


    def _get_aggregator(self):
        return ResultsGroup(lookup={"angles": ResultsGroup.ndarray_vstack})


    def _conclude(self):
        self.results.angles = np.rad2deg(np.array(self.results.angles))

    def plot(self, ax=None, ref=False, **kwargs):
        pass

    @property
    def angles(self):
        wmsg = (
            "The `angle` attribute was deprecated in MDAnalysis 2.0.0 "
            "and will be removed in MDAnalysis 3.0.0. Please use "
            "`results.angles` instead"
        )
        warnings.warn(wmsg, DeprecationWarning)
        return self.results.angles


class Janin(Ramachandran):

    def __init__(
        self,
        atomgroup,
        select_remove="resname ALA CYS* GLY PRO SER THR VAL",
        select_protein="protein",
        **kwargs,
    ):
        r"""Parameters
        ----------
        atomgroup : AtomGroup or ResidueGroup
            atoms for residues for which :math:`\chi_1` and :math:`\chi_2` are
            calculated

        select_remove : str
            selection string to remove residues that do not have :math:`chi_2`
            angles

        select_protein : str
            selection string to subselect protein-only residues from
            `atomgroup` to check that only amino acids are selected; if you
            have non-standard amino acids then adjust this selection to include
            them

        Raises
        ------
        ValueError
             if the final selection of residues is not contained within the
             protein (as determined by
             ``atomgroup.select_atoms(select_protein)``)

        ValueError
             if not enough or too many atoms are found for a residue in the
             selection, usually due to missing atoms or alternative locations,
             or due to non-standard residues


        .. versionchanged:: 2.0.0
           `select_remove` and `select_protein` keywords were added.
           :attr:`angles` results are now stored in a
           :class:`MDAnalysis.analysis.base.Results` instance.
        """
        super(Ramachandran, self).__init__(
            atomgroup.universe.trajectory, **kwargs
        )
        self.atomgroup = atomgroup
        residues = atomgroup.residues
        protein = atomgroup.select_atoms(select_protein).residues
        remove = residues.atoms.select_atoms(select_remove).residues

        if not residues.issubset(protein):
            raise ValueError(
                "Found atoms outside of protein. Only atoms "
                "inside of a protein "
                f"(select_protein='{select_protein}') can be "
                "used to calculate dihedrals."
            )
        elif len(remove) != 0:
            warnings.warn(
                f"All residues selected with '{select_remove}' "
                "have been removed from the selection."
            )
            residues = residues.difference(remove)

        self.ag1 = residues.atoms.select_atoms("name N")
        self.ag2 = residues.atoms.select_atoms("name CA")
        self.ag3 = residues.atoms.select_atoms("name CB")
        self.ag4 = residues.atoms.select_atoms("name CG CG1")
        self.ag5 = residues.atoms.select_atoms("name CD CD1 OD1 ND1 SD")

        if any(
            len(self.ag1) != len(ag)
            for ag in [self.ag2, self.ag3, self.ag4, self.ag5]
        ):
            raise ValueError(
                "Too many or too few atoms selected. Check for "
                "missing or duplicate atoms in topology."
            )

    def _conclude(self):
        self.results.angles = (
            np.rad2deg(np.array(self.results.angles)) + 360
        ) % 360

    def plot(self, ax=None, ref=False, **kwargs):
        pass
