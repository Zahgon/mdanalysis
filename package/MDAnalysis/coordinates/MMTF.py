
import warnings
import mmtf

from . import base
from ..core.universe import Universe
from ..lib.util import cached, store_init_arguments
from ..due import due, Doi


def _parse_mmtf(fn):
    if fn.endswith("gz"):
        return mmtf.parse_gzip(fn)
    else:
        return mmtf.parse(fn)


class MMTFReader(base.SingleFrameReaderBase):

    format = "MMTF"

    @store_init_arguments
    def __init__(self, filename, convert_units=True, n_atoms=None, **kwargs):
        wmsg = (
            "The MMTF Reader is deprecated and will be removed in "
            "MDAnalysis version 3.0.0"
        )
        warnings.warn(wmsg, DeprecationWarning)

        super(MMTFReader, self).__init__(
            filename, convert_units, n_atoms, **kwargs
        )

    @staticmethod
    def _format_hint(thing):
        pass

    @due.dcite(
        Doi("10.1371/journal.pcbi.1005575"),
        description="MMTF Reader",
        path="MDAnalysis.coordinates.MMTF",
    )
    def _read_first_frame(self):
        if isinstance(self.filename, mmtf.MMTFDecoder):
            top = self.filename
        else:
            top = _parse_mmtf(self.filename)
        self.n_atoms = top.num_atoms

        self.ts = ts = self._Timestep(self.n_atoms, **self._ts_kwargs)
        ts._pos[:, 0] = top.x_coord_list
        ts._pos[:, 1] = top.y_coord_list
        ts._pos[:, 2] = top.z_coord_list
        if not top.unit_cell is None:
            ts.dimensions = top.unit_cell

        return ts
