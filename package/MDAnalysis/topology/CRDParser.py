
import numpy as np

from ..lib.util import openany, FORTRANReader
from .base import TopologyReaderBase, change_squash
from ..core.topology import Topology
from ..core.topologyattrs import (
    Atomids,
    Atomnames,
    Resids,
    Resnames,
    Resnums,
    Segids,
    Tempfactors,
)


class CRDParser(TopologyReaderBase):

    format = "CRD"

    def parse(self, **kwargs):
        """Create the Topology object

        Returns
        -------
        MDAnalysis Topology object

        Todo
        ----
        Could use the resnum and temp factor better
        """
        extformat = FORTRANReader(
            "2I10,2X,A8,2X,A8,3F20.10,2X,A8,2X,A8,F20.10"
        )
        stdformat = FORTRANReader("2I5,1X,A4,1X,A4,3F10.5,1X,A4,1X,A4,F10.5")

        atomids = []
        atomnames = []
        tempfactors = []
        resids = []
        resnames = []
        resnums = []
        segids = []

        with openany(self.filename) as crd:
            for linenum, line in enumerate(crd):
                if line.split()[0] == "*":
                    continue
                elif line.split()[-1] == "EXT" and int(line.split()[0]):
                    r = extformat
                    continue
                elif (
                    line.split()[0] == line.split()[-1]
                    and line.split()[0] != "*"
                ):
                    r = stdformat
                    continue
                try:
                    (
                        serial,
                        resnum,
                        resName,
                        name,
                        x,
                        y,
                        z,
                        segid,
                        resid,
                        tempFactor,
                    ) = r.read(line)
                except Exception:
                    errmsg = (
                        f"Check CRD format at line {linenum + 1}: "
                        f"{line.rstrip()}"
                    )
                    raise ValueError(errmsg) from None

                atomids.append(serial)
                atomnames.append(name)
                tempfactors.append(tempFactor)
                resids.append(resid)
                resnames.append(resName)
                resnums.append(resnum)
                segids.append(segid)

        atomids = np.array(atomids, dtype=np.int32)
        atomnames = np.array(atomnames, dtype=object)
        tempfactors = np.array(tempfactors, dtype=np.float32)
        resids = np.array(resids, dtype=np.int32)
        resnames = np.array(resnames, dtype=object)
        resnums = np.array(resnums, dtype=np.int32)
        segids = np.array(segids, dtype=object)

        atom_residx, (res_resids, res_resnames, res_resnums, res_segids) = (
            change_squash(
                (resids, resnames), (resids, resnames, resnums, segids)
            )
        )
        res_segidx, (seg_segids,) = change_squash((res_segids,), (res_segids,))

        top = Topology(
            len(atomids),
            len(res_resids),
            len(seg_segids),
            attrs=[
                Atomids(atomids),
                Atomnames(atomnames),
                Tempfactors(tempfactors),
                Resids(res_resids),
                Resnames(res_resnames),
                Resnums(res_resnums),
                Segids(seg_segids),
            ],
            atom_resindex=atom_residx,
            residue_segindex=res_segidx,
        )

        return top
