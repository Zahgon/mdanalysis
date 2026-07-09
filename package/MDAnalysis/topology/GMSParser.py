
import re
import numpy as np

from ..lib.util import openany
from .base import TopologyReaderBase
from ..core.topology import Topology
from ..core.topologyattrs import (
    Atomids,
    Atomnames,
    Resids,
    Resnums,
    Segids,
    AtomAttr,
)


class AtomicCharges(AtomAttr):
    attrname = "atomiccharges"
    singular = "atomiccharge"
    per_object = "atom"


class GMSParser(TopologyReaderBase):

    format = "GMS"

    def parse(self, **kwargs):
        """Read list of atoms from a GAMESS file."""
        names = []
        at_charges = []

        with openany(self.filename) as inf:
            while True:
                line = inf.readline()
                if not line:
                    raise EOFError
                if re.match(
                    r"^\s+ATOM\s+ATOMIC\s+COORDINATES\s*\(BOHR\).*", line
                ):
                    break
            line = inf.readline()  # skip

            while True:
                line = inf.readline()
                _m = re.match(
                    r"^\s*([A-Za-z_][A-Za-z_0-9]*)\s+([0-9]+\.[0-9]+)\s+(\-?[0-9]+\.[0-9]+)\s+(\-?[0-9]+\.[0-9]+)\s+(\-?[0-9]+\.[0-9]+).*",
                    line,
                )
                if _m is None:
                    break
                name = _m.group(1)
                at_charge = int(float(_m.group(2)))

                names.append(name)
                at_charges.append(at_charge)

        n_atoms = len(names)
        attrs = [
            Atomids(np.arange(n_atoms) + 1),
            Atomnames(np.array(names, dtype=object)),
            AtomicCharges(np.array(at_charges, dtype=np.int32)),
            Resids(np.array([1])),
            Resnums(np.array([1])),
            Segids(np.array(["SYSTEM"], dtype=object)),
        ]
        top = Topology(n_atoms, 1, 1, attrs=attrs)

        return top
