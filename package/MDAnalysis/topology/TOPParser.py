
import numpy as np
import itertools

from ..guesser.tables import Z2SYMB
from ..lib.util import openany, FORTRANReader
from .base import TopologyReaderBase, change_squash
from ..core.topology import Topology
from ..core.topologyattrs import (
    Atomnames,
    Atomtypes,
    Atomids,
    Charges,
    Elements,
    Masses,
    Resnames,
    Resids,
    Resnums,
    Segids,
    ChainIDs,
    AtomAttr,
    Bonds,
    Angles,
    Dihedrals,
    Impropers,
)

import warnings
import logging

logger = logging.getLogger("MDAnalysis.topology.TOPParser")


class TypeIndices(AtomAttr):

    attrname = "type_indices"
    singular = "type_index"
    level = "atom"


class TOPParser(TopologyReaderBase):

    format = ["TOP", "PRMTOP", "PARM7"]

    def parse(self, **kwargs):
        """Parse Amber PRMTOP topology file *filename*.

        Returns
        -------
        A MDAnalysis Topology object
        """
        sections = {
            "ATOM_NAME": (1, 20, self.parse_names, "name", 0),
            "CHARGE": (1, 5, self.parse_charges, "charge", 0),
            "ATOMIC_NUMBER": (1, 10, self.parse_elements, "elements", 0),
            "MASS": (1, 5, self.parse_masses, "mass", 0),
            "ATOM_TYPE_INDEX": (
                1,
                10,
                self.parse_type_indices,
                "type_indices",
                0,
            ),
            "AMBER_ATOM_TYPE": (1, 20, self.parse_types, "types", 0),
            "RESIDUE_LABEL": (1, 20, self.parse_resnames, "resname", 11),
            "RESIDUE_POINTER": (1, 10, self.parse_residx, "respoint", 11),
            "BONDS_INC_HYDROGEN": (3, 10, self.parse_bonded, "bondh", 2),
            "BONDS_WITHOUT_HYDROGEN": (3, 10, self.parse_bonded, "bonda", 3),
            "ANGLES_INC_HYDROGEN": (4, 10, self.parse_bonded, "angh", 4),
            "ANGLES_WITHOUT_HYDROGEN": (4, 10, self.parse_bonded, "anga", 5),
            "DIHEDRALS_INC_HYDROGEN": (5, 10, self.parse_bonded, "dihh", 6),
            "DIHEDRALS_WITHOUT_HYDROGEN": (
                5,
                10,
                self.parse_bonded,
                "diha",
                7,
            ),
            "RESIDUE_CHAINID": (1, 20, self.parse_chainids, "segids", 11),
        }

        attrs = {}  # empty dict for attrs that we'll fill

        with openany(self.filename) as self.topfile:
            header = next(self.topfile)
            if not header.startswith("%VE"):
                raise ValueError(
                    "{0} is not a valid TOP file. %VE Missing in header"
                    "".format(self.filename)
                )
            title = next(self.topfile).split()

            if not (title[1] == "TITLE"):
                if title[1] == "CTITLE":
                    emsg = (
                        "{0} is detected as a Chamber-style TOP file. "
                        "At this time MDAnalysis does not support such "
                        "topologies".format(self.filename)
                    )
                else:
                    emsg = (
                        "{0} is not a valid TOP file. "
                        "'TITLE' missing in header".format(self.filename)
                    )
                raise ValueError(emsg)

            while not header.startswith("%FLAG POINTERS"):
                header = next(self.topfile)
            next(self.topfile)

            topremarks = [next(self.topfile).strip() for i in range(4)]
            sys_info = [int(k) for i in topremarks for k in i.split()]

            header = next(self.topfile)
            next_section = header.split("%FLAG")[1].strip()

            while next_section is not None:
                try:
                    (num_per_record, per_line, func, name, sect_num) = (
                        sections[next_section]
                    )
                except KeyError:

                    def next_getter():
                        return self.skipper()

                else:
                    num = sys_info[sect_num] * num_per_record
                    numlines = num // per_line
                    if num % per_line != 0:
                        numlines += 1

                    attrs[name] = func(num_per_record, numlines)

                    def next_getter():
                        return next(self.topfile)

                try:
                    line = next_getter()
                    if numlines == 0 and not line.strip():
                        line = next_getter()
                except StopIteration:
                    next_section = None
                else:
                    try:
                        next_section = line.split("%FLAG")[1].strip()
                    except IndexError:
                        errmsg = (
                            f"%FLAG section not found, formatting error "
                            f"for PARM7 file {self.filename} "
                        )
                        raise IndexError(errmsg) from None

        n_atoms = len(attrs["name"])

        resptrs = attrs.pop("respoint")
        resptrs.append(n_atoms)
        residx = np.zeros(n_atoms, dtype=np.int32)
        for i, (x, y) in enumerate(zip(resptrs[:-1], resptrs[1:])):
            residx[x:y] = i

        n_res = len(attrs["resname"])

        attrs["bonds"] = Bonds(
            [
                i
                for i in itertools.chain(
                    attrs.pop("bonda"), attrs.pop("bondh")
                )
            ]
        )

        attrs["angles"] = Angles(
            [i for i in itertools.chain(attrs.pop("anga"), attrs.pop("angh"))]
        )

        attrs["dihedrals"], attrs["impropers"] = self.parse_dihedrals(
            attrs.pop("diha"), attrs.pop("dihh")
        )

        if "elements" not in attrs:
            msg = (
                "ATOMIC_NUMBER record not found, elements attribute will "
                "not be populated. If needed these can be guessed using "
                "universe.guess_TopologyAttrs(to_guess=['elements'])."
            )
            logger.warning(msg)
            warnings.warn(msg)
        elif np.any(attrs["elements"].values == ""):
            msg = (
                "Unknown ATOMIC_NUMBER value found for some atoms, these "
                "have been given an empty element record. If needed these "
                "can be guessed using "
                "universe.guess_TopologyAttrs(to_guess=['elements'])."
            )
            logger.warning(msg)
            warnings.warn(msg)

        attrs["atomids"] = Atomids(np.arange(n_atoms) + 1)
        attrs["resids"] = Resids(np.arange(n_res) + 1)
        attrs["resnums"] = Resnums(np.arange(n_res) + 1)

        if "segids" in attrs and len(attrs["segids"]) == n_res:
            segidx, (segids,) = change_squash(
                (attrs["segids"],), (attrs["segids"],)
            )
            chainids = [attrs["segids"][r] for r in residx]

            attrs["segids"] = Segids(segids)
            attrs["ChainIDs"] = ChainIDs(chainids)
            n_segs = len(segids)
        else:
            if "segids" in attrs:
                msg = (
                    f"Number of residues ({n_res}) does not match number of "
                    f"%RESIDUE_CHAINID ({len(attrs['segids'])}). Skipping section."
                )
                logger.warning(msg)
                warnings.warn(msg)
            attrs["segids"] = Segids(np.array(["SYSTEM"], dtype=object))
            segidx = None
            n_segs = 1

        top = Topology(
            n_atoms,
            n_res,
            n_segs,
            attrs=list(attrs.values()),
            atom_resindex=residx,
            residue_segindex=segidx,
        )

        return top

    def skipper(self):
        """TOPParser :class: helper function, skips lines of input parm7 file
        until we find the next %FLAG entry and return that

        Returns
        -------
        line : string
            String containing the current line of the parm7 file
        """
        line = next(self.topfile)
        while not line.startswith("%FLAG"):
            line = next(self.topfile)
        return line

    def parse_names(self, num_per_record, numlines):
        pass

    def parse_resnames(self, num_per_record, numlines):
        pass

    def parse_charges(self, num_per_record, numlines):
        pass

    def parse_masses(self, num_per_record, numlines):
        pass

    def parse_elements(self, num_per_record, numlines):
        pass

    def parse_types(self, num_per_record, numlines):
        pass

    def parse_type_indices(self, num_per_record, numlines):
        pass

    def parse_residx(self, num_per_record, numlines):
        pass

    def parse_chunks(self, data, chunksize):
        pass

    def parse_bonded(self, num_per_record, numlines):
        pass

    def parsesection_mapper(self, numlines, mapper):
        pass

    def parse_dihedrals(self, diha, dihh):
        """Combines hydrogen and non-hydrogen containing AMBER dihedral lists
        and extracts sublists for conventional dihedrals and improper angles

        Parameters
        ----------
        diha : list of tuples
            The atom ids of dihedrals not involving hydrogens
        dihh : list of tuples
            The atom ids of dihedrals involving hydrogens

        Returns
        -------
        dihedrals : :class:`Dihedrals`
            A :class:`Dihedrals` instance containing a list of all unique
            dihedrals as defined by the parm7 file
        impropers : :class:`Impropers`
            A :class:`Impropers` instance containing a list of all unique
            improper dihedrals as defined by the parm7 file

        Note
        ----
        As detailed in `the specification`_, the dihedral sections
        of parm7 files contain information about both conventional dihedrals
        and impropers. The following must be accounted for:
        1) If the fourth atom in a dihedral entry is given a negative value,
        this indicates that it is an improper.
        2) If the third atom in a dihedral entry is given a negative value,
        this indicates that it 1-4 NB interactions are ignored for this
        dihedrals. This could be due to the dihedral within a ring, or if it is
        part of a multi-term dihedral definition or if it is an improper.

        .. _`the specification`: https://ambermd.org/FileFormats.php#topo.cntrl
        """
        improp = []
        dihed = []
        for i in itertools.chain(diha, dihh):
            if i[3] < 0:
                improp.append(i[:2] + (abs(i[2]),) + (abs(i[3]),))
            elif i[2] < 0:
                vals = i[:2] + (abs(i[2]),) + i[3:]
                dihed.append(vals)
            else:
                dihed.append(i)
        dihed = sorted(set(dihed))
        dihedrals = Dihedrals(dihed)
        impropers = Impropers(improp)
        return dihedrals, impropers

    def parse_chainids(self, num_per_record: int, numlines: int):
        pass
