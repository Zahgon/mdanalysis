

from . import base


class SelectionWriter(base.SelectionWriterBase):
    format = ["Gromacs", "ndx"]
    ext = "ndx"
    default_numterms = 12

    def _translate(self, atoms, **kwargs):
        return [str(atom.index + 1) for atom in atoms]

    def _write_head(self, out, **kwargs):
        out.write("[ {name!s} ]\n".format(**kwargs))
