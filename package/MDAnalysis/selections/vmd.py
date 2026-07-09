

from . import base


class SelectionWriter(base.SelectionWriterBase):
    format = "VMD"
    ext = "vmd"
    continuation = "\\"
    commentfmt = "# %s"

    def _write_head(self, out, **kwargs):
        out.write(self.comment("MDAnalysis VMD selection"))
        out.write("atomselect macro {name!s} {{index ".format(**kwargs))

    def _translate(self, atoms, **kwargs):
        return [str(atom.index) for atom in atoms]

    def _write_tail(self, out, **kwargs):
        out.write("}")
