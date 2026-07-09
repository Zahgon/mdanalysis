

from ..core._get_readers import get_reader_for
from ..core.topology import Topology
from .base import TopologyReaderBase


class MinimalParser(TopologyReaderBase):

    format = "MINIMAL"

    def parse(self, **kwargs):
        """Return the minimal *Topology* object"""
        try:
            n_atoms = kwargs["n_atoms"]
        except KeyError:
            reader = get_reader_for(self.filename)
            n_atoms = reader.parse_n_atoms(self.filename, **kwargs)

        return Topology(n_atoms, 1, 1)
