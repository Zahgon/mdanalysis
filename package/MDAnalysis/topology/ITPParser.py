
from collections import defaultdict
import os

import logging
import numpy as np

import warnings
from ..lib.util import openany
from ..guesser.tables import SYMB2Z
from ..guesser.default_guesser import DefaultGuesser
from .base import TopologyReaderBase, change_squash, reduce_singular
from ..core.topologyattrs import (
    Atomids,
    Atomnames,
    Atomtypes,
    Masses,
    Moltypes,
    Molnums,
    Charges,
    Resids,
    Resnums,
    Resnames,
    Segids,
    Bonds,
    Angles,
    Dihedrals,
    Impropers,
    AtomAttr,
    Elements,
)
from ..core.topology import Topology


class Chargegroups(AtomAttr):

    attrname = "chargegroups"
    singular = "chargegroup"


class GmxTopIterator:

    def __init__(self, path, include_dir, defines):
        self._original_defines = defines
        self.defines = dict(**defines)  # copy
        self.include_dir = include_dir
        self.file_stack = [path]
        self.starting_file = path


    def __iter__(self):
        for line in self.iter_from_file(self.starting_file):
            yield line






    def skip_until_else(self, infile):
        pass

    def skip_until_endif(self, infile):
        pass



class Molecule:

    def __init__(self, name):
        self.name = name
        self.ids = []
        self.types = []
        self.resids = []
        self.resnames = []
        self.names = []
        self.chargegroups = []
        self.charges = []
        self.masses = []

        self.bonds = defaultdict(list)
        self.angles = defaultdict(list)
        self.dihedrals = defaultdict(list)
        self.impropers = defaultdict(list)

        self.parsers = {
            "atoms": self.parse_atoms,
            "bonds": self.parse_bonds,
            "angles": self.parse_angles,
            "dihedrals": self.parse_dihedrals,
            "constraints": self.parse_constraints,
            "settles": self.parse_settles,
        }

        self.resolved_residue_attrs = False






    def parse_dihedrals(self, line):
        dih = self.add_param(
            line,
            self.dihedrals,
            n_funct=4,
            funct_values=(1, 3, 5, 8, 9, 10, 11),
        )
        if not dih:
            self.add_param(
                line, self.impropers, n_funct=4, funct_values=(2, 4)
            )



    def resolve_residue_attrs(self):
        """Figure out residue borders and assign moltypes and molnums"""
        resids = np.array(self.resids, dtype=np.int32)
        resnames = np.array(self.resnames, dtype=object)
        self.residx, (self.resids, resnames) = change_squash(
            (resids,), (resids, resnames)
        )
        self.resnames = list(resnames)
        self.moltypes = [self.name] * len(self.resids)
        self.molnums = np.array([1] * len(self.resids))

        self.resolved_residue_attrs = True

    def shift_indices(
        self, atomid=0, resid=0, molnum=0, cgnr=0, n_res=0, n_atoms=0
    ):
        """
        Get attributes ready for adding onto a larger topology.

        Shifts atom indices, residue indices, molnums, and chargegroup numbers.

        Returns
        -------
        atom_attrs: list of lists
            attributes in the [ atoms ] section

        new_params: list of dicts
            Bonds, angles, dihedrals, impropers as dicts of shape {indices: parameters}

        molnums: list
        moltypes: list
        residx: list
        """
        if not self.resolved_residue_attrs:
            self.resolve_residue_attrs()

        resids = list(np.array(self.resids) + resid)
        residx = list(np.array(self.residx) + n_res)
        molnums = list(np.array(self.molnums) + molnum)
        ids = list(np.array(self.ids, dtype=int) + atomid)

        try:
            cg = np.array(self.chargegroups, dtype=int)
        except ValueError:
            cg = np.arange(1, len(self.chargegroups) + 1)
        chargegroups = list(cg + cgnr)

        atom_order = [
            ids,
            self.types,
            resids,
            self.resnames,
            self.names,
            chargegroups,
            self.charges,
            self.masses,
        ]

        new_params = []
        for p in self.params:
            new = {}
            for indices, values in p.items():
                new[tuple(np.array(indices) + n_atoms)] = values
            new_params.append(new)

        return atom_order, new_params, molnums, self.moltypes, residx

    def add_param(self, line, container, n_funct=2, funct_values=None):
        """Add defined GROMACS directive lines, only if the funct is in ``funct_values``"""
        if funct_values is None:
            funct_values = []
        values = line.split()
        funct = int(values[n_funct])
        if funct in funct_values:
            try:
                ids = self.index_ids(values[:n_funct])
                container[ids].append(funct)
            except ValueError:
                pass
            return True
        else:
            return False

    def index_ids(self, values):
        """
        Get indices of atom ids (list of strings)
        """
        return tuple(map(self.ids.index, values))


class ITPParser(TopologyReaderBase):

    format = "ITP"

    def parse(
        self,
        include_dir="/usr/local/gromacs/share/gromacs/top/",
        infer_system=True,
        **kwargs,
    ):
        """Parse ITP file into Topology

        Parameters
        ----------
        include_dir: str, optional
            A directory in which to look for other files included
            from the original file, if the files are not first found
            in the current directory.
            Default: "/usr/local/gromacs/share/gromacs/top/"

        infer_system: bool, optional (default True)
            If a ``[ molecules ]`` directive is not found within the the
            topology file, create a Topology with one of every
            ``[ moleculetype ]`` defined. If a ``[ molecules ]`` directive is
            found, this keyword is ignored.

        Returns
        -------
        MDAnalysis *Topology* object
        """

        self.atomtypes = {}
        self.molecules = {}
        self._molecules = []  # for order
        self.current_mol = None
        self.parser = self._pass
        self.system_molecules = []

        with openany(self.filename) as itpfile:
            self.lines = GmxTopIterator(itpfile, include_dir, kwargs)
            for line in self.lines:
                if "[" in line and "]" in line:
                    section = line.split("[")[1].split("]")[0].strip()

                    if section == "atomtypes":
                        self.parser = self.parse_atomtypes

                    elif section == "moleculetype":
                        self.parser = self.parse_moleculetype

                    elif section == "molecules":
                        self.parser = self.parse_molecules

                    elif self.current_mol:
                        self.parser = self.current_mol.parsers.get(
                            section, self._pass
                        )

                    else:
                        self.parser = self._pass

                else:
                    self.parser(line)

        if not self.system_molecules and infer_system:
            self.system_molecules = [x.name for x in self._molecules]

        self.build_system()

        self.types = np.array(self.types)
        self.charges = np.array(self.charges, dtype=object)
        self.masses = np.array(self.masses, dtype=object)

        if not all(self.charges):
            empty = self.charges == ""
            self.charges[empty] = [
                (
                    self.atomtypes.get(x)["charge"]
                    if x in self.atomtypes.keys()
                    else ""
                )
                for x in self.types[empty]
            ]

        if not all(self.masses):
            empty = self.masses == ""
            self.masses[empty] = [
                (
                    self.atomtypes.get(x)["mass"]
                    if x in self.atomtypes.keys()
                    else ""
                )
                for x in self.types[empty]
            ]

        attrs = []
        for vals, Attr, dtype in (
            (self.ids, Atomids, np.int32),
            (self.types, Atomtypes, object),
            (self.names, Atomnames, object),
            (self.chargegroups, Chargegroups, np.int32),
            (self.charges, Charges, np.float32),
        ):
            if all(vals):
                attrs.append(Attr(np.array(vals, dtype=dtype)))

        if not all(self.masses):
            empty = self.masses == ""
            self.masses[empty] = Masses.missing_value_label

        attrs.append(
            Masses(np.array(self.masses, dtype=np.float64), guessed=False)
        )

        self.elements = DefaultGuesser(None).guess_types(self.types)
        if all(e.capitalize() in SYMB2Z for e in self.elements):
            attrs.append(
                Elements(np.array(self.elements, dtype=object), guessed=True)
            )
            warnings.warn(
                "The elements attribute has been populated by guessing "
                "elements from atom types. This behaviour has been "
                "temporarily added to the ITPParser as we transition "
                "to the new guessing API. "
                "This behavior will be removed in release 3.0. "
                "Please see issue #4698 for more information. ",
                DeprecationWarning,
            )
        else:
            warnings.warn(
                "Element information is missing, elements attribute "
                "will not be populated. If needed these can be "
                "guessed using universe.guess_TopologyAttrs("
                "to_guess=['elements'])."
            )

        resids = np.array(self.resids, dtype=np.int32)
        resnames = np.array(self.resnames, dtype=object)
        molnums = np.array(self.molnums, dtype=np.int32)
        attrs.append(Resids(resids))
        attrs.append(Resnums(resids.copy()))
        attrs.append(Resnames(resnames))
        attrs.append(Moltypes(np.array(self.moltypes, dtype=object)))
        attrs.append(Molnums(molnums))

        n_atoms = len(self.ids)
        n_residues = len(self.resids)
        n_segments = len(self.system_molecules)
        attrs.append(Segids(np.array(self.system_molecules, dtype=object)))
        segidx = molnums - 1

        top = Topology(
            n_atoms,
            n_residues,
            n_segments,
            attrs=attrs,
            atom_resindex=self.residx,
            residue_segindex=segidx,
        )

        for dct, Attr, attrname in (
            (self.bonds, Bonds, "bonds"),
            (self.angles, Angles, "angles"),
            (self.dihedrals, Dihedrals, "dihedrals"),
            (self.impropers, Impropers, "impropers"),
        ):
            if dct:
                indices, types = zip(*list(dct.items()))
            else:
                indices, types = [], []

            types = [reduce_singular(t) for t in types]

            tattr = Attr(indices, types=types)
            top.add_TopologyAttr(tattr)

        return top

    def _pass(self, line):
        pass




    def build_system(self):
        self.ids = []
        self.types = []
        self.resids = []
        self.resnames = []
        self.names = []
        self.chargegroups = []
        self.charges = []
        self.masses = []
        self.moltypes = []
        self.molnums = []
        self.residx = []

        self.atom_order = [
            self.ids,
            self.types,
            self.resids,
            self.resnames,
            self.names,
            self.chargegroups,
            self.charges,
            self.masses,
        ]

        self.bonds = defaultdict(list)
        self.angles = defaultdict(list)
        self.dihedrals = defaultdict(list)
        self.impropers = defaultdict(list)

        self.params = [self.bonds, self.angles, self.dihedrals, self.impropers]

        for i, moltype in enumerate(self.system_molecules):
            mol = self.molecules[moltype]

            atomid = self.ids[-1] if self.ids else 0
            resid = self.resids[-1] if self.resids else 0
            cgnr = self.chargegroups[-1] if self.chargegroups else 0
            n_res = len(self.resids)
            n_atoms = len(self.ids)

            shifted = mol.shift_indices(
                atomid=atomid,
                resid=resid,
                n_res=n_res,
                cgnr=cgnr,
                molnum=i,
                n_atoms=n_atoms,
            )
            atom_order, params, molnums, moltypes, residx = shifted

            for system_attr, mol_attr in zip(self.atom_order, atom_order):
                system_attr.extend(mol_attr)

            self.moltypes.extend(moltypes)
            self.molnums.extend(molnums)
            self.residx.extend(residx)

            for system_param, mol_param in zip(self.params, params):
                system_param.update(mol_param)
