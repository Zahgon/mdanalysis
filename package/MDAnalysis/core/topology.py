
import contextlib

import numpy as np
import typing

from .topologyattrs import Atomindices, Resindices, Segindices
from ..exceptions import NoDataError


def make_downshift_arrays(upshift, nparents):
    pass


class TransTable(object):

    def __init__(
        self,
        n_atoms,
        n_residues,
        n_segments,  # Size of tables
        atom_resindex=None,
        residue_segindex=None,  # Contents of tables
    ):
        self.n_atoms = n_atoms
        self.n_residues = n_residues
        self.n_segments = n_segments

        if atom_resindex is None:
            self._AR = np.zeros(n_atoms, dtype=np.intp)
        else:
            self._AR = np.asarray(atom_resindex, dtype=np.intp).copy()
            if not len(self._AR) == n_atoms:
                raise ValueError("atom_resindex must be len n_atoms")
        self._RA = None

        if residue_segindex is None:
            self._RS = np.zeros(n_residues, dtype=np.intp)
        else:
            self._RS = np.asarray(residue_segindex, dtype=np.intp).copy()
            if not len(self._RS) == n_residues:
                raise ValueError("residue_segindex must be len n_residues")
        self._SR = None

    def copy(self):
        """Return a deepcopy of this Transtable"""
        return self.__class__(
            self.n_atoms,
            self.n_residues,
            self.n_segments,
            atom_resindex=self._AR,
            residue_segindex=self._RS,
        )



    @property
    def size(self):
        pass

    def atoms2residues(self, aix):
        """Get residue indices for each atom.

        Parameters
        ----------
        aix : array
            atom indices

        Returns
        -------
        rix : array
            residue index for each atom

        """
        return self._AR[aix]

    def residues2atoms_1d(self, rix):
        """Get atom indices collectively represented by given residue indices.

        Parameters
        ----------
        rix : array
            residue indices

        Returns
        -------
        aix : array
            indices of atoms present in residues, collectively

        """
        RA = self.RA
        try:
            return np.concatenate(RA[rix])
        except ValueError:  # rix is not iterable or empty
            return RA[rix].astype(np.intp, copy=True)

    def residues2atoms_2d(self, rix):
        """Get atom indices represented by each residue index.

        Parameters
        ----------
        rix : array
            residue indices

        Returns
        -------
        raix : list
            each element corresponds to a residue index, in order given in
            `rix`, with each element being an array of the atom indices present
            in that residue

        """
        RA = self.RA
        try:
            return [RA[r].copy() for r in rix]
        except TypeError:
            return [RA[rix].copy()]  # why would this be singular for 2d?

    def residues2segments(self, rix):
        """Get segment indices for each residue.

        Parameters
        ----------
        rix : array
            residue indices

        Returns
        -------
        six : array
            segment index for each residue

        """
        return self._RS[rix]

    def segments2residues_1d(self, six):
        """Get residue indices collectively represented by given segment indices

        Parameters
        ----------
        six : array
            segment indices

        Returns
        -------
        rix : array
            sorted indices of residues present in segments, collectively

        """
        SR = self.SR
        try:
            return np.concatenate(SR[six])
        except ValueError:  # six is not iterable or empty
            return SR[six].astype(np.intp, copy=True)

    def segments2residues_2d(self, six):
        """Get residue indices represented by each segment index.

        Parameters
        ----------
        six : array
            residue indices

        Returns
        -------
        srix : list
            each element corresponds to a segment index, in order given in
            `six`, with each element being an array of the residue indices
            present in that segment

        """
        SR = self.SR
        try:
            return [SR[s].copy() for s in six]
        except TypeError:
            return [SR[six].copy()]

    def atoms2segments(self, aix):
        """Get segment indices for each atom.

        Parameters
        ----------
        aix : array
            atom indices

        Returns
        -------
        rix : array
            segment index for each atom

        """
        rix = self.atoms2residues(aix)
        return self.residues2segments(rix)

    def segments2atoms_1d(self, six):
        """Get atom indices collectively represented by given segment indices.

        Parameters
        ----------
        six : array
            segment indices

        Returns
        -------
        aix : array
            sorted indices of atoms present in segments, collectively

        """
        rix = self.segments2residues_1d(six)
        return self.residues2atoms_1d(rix)

    def segments2atoms_2d(self, six):
        """Get atom indices represented by each segment index.

        Parameters
        ----------
        six : array
            residue indices

        Returns
        -------
        saix : list
            each element corresponds to a segment index, in order given in
            `six`, with each element being an array of the atom indices present
            in that segment

        """
        rixs = self.segments2residues_2d(six)
        return [self.residues2atoms_1d(rix) for rix in rixs]

    def move_atom(self, aix, rix):
        """Move aix to be in rix"""
        self._AR[aix] = rix
        self._RA = None

    def move_residue(self, rix, six):
        pass



    def __getstate__(self):
        attrs = self.__dict__
        attrs["_RA"] = None
        attrs["_SR"] = None
        return attrs


class Topology(object):

    def __init__(
        self,
        n_atoms=1,
        n_res=1,
        n_seg=1,
        attrs=None,
        atom_resindex=None,
        residue_segindex=None,
    ):
        """
        Parameters
        ----------
        n_atoms : int
            number of atoms in topology. Must be larger then 1 at each level
        n_residues : int
            number of residues in topology. Must be larger then 1 at each level
        n_segments : int
            number of segments in topology. Must be larger then 1 at each level
        attrs : TopologyAttr objects
            components of the topology to be included
        atom_resindex : array
            1-D array giving the resindex of each atom in the system
        residue_segindex : array
            1-D array giving the segindex of each residue in the system

        """
        self.tt = TransTable(
            n_atoms,
            n_res,
            n_seg,
            atom_resindex=atom_resindex,
            residue_segindex=residue_segindex,
        )

        if attrs is None:
            attrs = []
        attrs.extend((Atomindices(), Resindices(), Segindices()))

        self.attrs = []
        for topologyattr in attrs:
            self.add_TopologyAttr(topologyattr)

    def copy(self):
        """Return a deepcopy of this Topology"""
        new = self.__class__(1, 1, 1)
        new.tt = self.tt.copy()
        for attr in self.attrs:
            if isinstance(attr, (Atomindices, Resindices, Segindices)):
                continue
            new.add_TopologyAttr(attr.copy())
        return new




    def add_TopologyAttr(self, topologyattr):
        """Add a new TopologyAttr to the Topology.

        Parameters
        ----------
        topologyattr : TopologyAttr

        """
        self.attrs.append(topologyattr)
        topologyattr.top = self
        self.__setattr__(topologyattr.attrname, topologyattr)

    def del_TopologyAttr(self, topologyattr):
        pass

    @property
    def guessed_attributes(self):
        pass

    @property
    def read_attributes(self):
        pass

    def add_Residue(self, segment, **new_attrs):
        pass

    def add_Segment(self, **new_attrs):
        pass
