
import itertools
import numpy as np
import warnings

from ..guesser.tables import SYMB2Z
from ..lib.util import openany
from .base import TopologyReaderBase
from ..core.topology import Topology
from ..guesser.tables import SYMB2Z
from ..core.topologyattrs import (
    Atomnames,
    Atomids,
    Atomtypes,
    Bonds,
    Resids,
    Resnums,
    Segids,
    Elements,
)


class TXYZParser(TopologyReaderBase):

    format = ["TXYZ", "ARC"]

    def parse(self, **kwargs):
        """Read the file and return the structure.

        Returns
        -------
        MDAnalysis Topology object
        """
        with openany(self.filename) as inf:
            natoms = int(inf.readline().split()[0])

            atomids = np.zeros(natoms, dtype=int)
            names = np.zeros(natoms, dtype=object)
            types = np.zeros(natoms, dtype=object)
            bonds = []

            fline = inf.readline()
            try:
                float(fline.split()[1])
            except ValueError:
                pass
            else:
                fline = inf.readline()
            for i, line in zip(range(natoms), itertools.chain([fline], inf)):
                line = line.split()
                atomids[i] = line[0]
                names[i] = line[1]
                types[i] = line[5]
                bonded_atoms = line[6:]
                for other_atom in bonded_atoms:
                    other_atom = int(other_atom) - 1
                    if i < other_atom:
                        bonds.append((i, other_atom))

        attrs = [
            Atomnames(names),
            Atomids(atomids),
            Atomtypes(types),
            Bonds(tuple(bonds)),
            Resids(np.array([1])),
            Resnums(np.array([1])),
            Segids(np.array(["SYSTEM"], dtype=object)),
        ]
        if all(n.capitalize() in SYMB2Z for n in names):
            attrs.append(Elements(np.array(names, dtype=object)))

        else:
            warnings.warn(
                "Element information is missing, elements attribute "
                "will not be populated. If needed these can be "
                "guessed using universe.guess_TopologyAttrs("
                "to_guess=['elements'])."
            )

        top = Topology(natoms, 1, 1, attrs=attrs)

        return top
