
import numpy as np

from ..lib.util import openany
from ..core.topologyattrs import (
    Atomnames,
    Atomids,
    Resids,
    Resnames,
    Resnums,
    Segids,
)
from ..core.topology import Topology
from .base import TopologyReaderBase, change_squash


class GROParser(TopologyReaderBase):

    format = "GRO"

    def parse(self, **kwargs):
        """Return the *Topology* object for this file"""
        with openany(self.filename) as inf:
            next(inf)
            n_atoms = int(next(inf))

            resids = np.zeros(n_atoms, dtype=np.int32)
            resnames = np.zeros(n_atoms, dtype=object)
            names = np.zeros(n_atoms, dtype=object)
            indices = np.zeros(n_atoms, dtype=np.int32)

            for i, line in enumerate(inf):
                if i == n_atoms:
                    break
                try:
                    resids[i] = int(line[:5])
                    resnames[i] = line[5:10].strip()
                    names[i] = line[10:15].strip()
                    indices[i] = int(line[15:20])
                except (ValueError, TypeError):
                    errmsg = (
                        f"Couldn't read the following line of the .gro file:\n"
                        f"{line}"
                    )
                    raise IOError(errmsg) from None
        if not np.all(names):
            missing = np.where(names == "")
            raise IOError(
                "Missing atom name on line: {0}" "".format(missing[0][0] + 3)
            )  # 2 header, 1 based

        if np.any(resids == 0):
            wraps = np.where(resids == 0)[0]
            diff = np.diff(wraps) != 1
            starts = np.hstack([wraps[0], wraps[1:][diff]])

            if starts[0] == 0:
                starts = starts[1:]

            for s in starts:
                resids[s:] += 100000

        residx, (new_resids, new_resnames) = change_squash(
            (resids, resnames), (resids, resnames)
        )

        attrs = [
            Atomnames(names),
            Atomids(indices),
            Resids(new_resids),
            Resnums(new_resids.copy()),
            Resnames(new_resnames),
            Segids(np.array(["SYSTEM"], dtype=object)),
        ]

        top = Topology(
            n_atoms=n_atoms,
            n_res=len(new_resids),
            n_seg=1,
            attrs=attrs,
            atom_resindex=residx,
            residue_segindex=None,
        )

        return top
