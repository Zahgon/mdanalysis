from . import base


class NullWriter(base.WriterBase):

    format = "NULL"
    multiframe = True
    units = {"time": "ps", "length": "Angstrom"}

    def __init__(self, filename, **kwargs):
        pass

    def _write_next_frame(self, obj):
        try:
            atoms = obj.atoms
        except AttributeError:
            errmsg = "Input obj is neither an AtomGroup or Universe"
            raise TypeError(errmsg) from None
