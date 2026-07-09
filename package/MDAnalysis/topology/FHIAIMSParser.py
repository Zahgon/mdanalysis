
import numpy as np

from ..lib.util import openany
from .base import TopologyReaderBase
from ..core.topology import Topology
from ..core.topologyattrs import (
    Atomnames,
    Atomids,
    Resids,
    Resnums,
    Segids,
    Elements,
)


class FHIAIMSParser(TopologyReaderBase):

    format = ["IN", "FHIAIMS"]

    def parse(self, **kwargs):
        """Read the file and return the structure.

        Returns
        -------
        MDAnalysis Topology object
        """
        names = []
        skip_tags = ["#", "lattice_vector", "initial_moment", "velocity"]
        with openany(self.filename) as inf:
            for line in inf:
                line = line.strip()
                if line.startswith("atom"):
                    names.append(line.split()[-1])
                    continue
                if any([line.startswith(tag) for tag in skip_tags]):
                    continue
                raise ValueError(
                    "Non-conforming line: ({0})in FHI-AIMS input file {0}".format(
                        line, self.filename
                    )
                )
            names = np.asarray(names)
            natoms = len(names)

        attrs = [
            Atomnames(names),
            Atomids(np.arange(natoms) + 1),
            Resids(np.array([1])),
            Resnums(np.array([1])),
            Segids(np.array(["SYSTEM"], dtype=object)),
            Elements(names),
        ]

        top = Topology(natoms, 1, 1, attrs=attrs)

        return top
