

from . import base


class SelectionWriter(base.SelectionWriterBase):
    format = ["PyMol", "pml"]
    ext = "pml"
    continuation = "\\"  # quoted backslash!
    commentfmt = "# %s"
    default_numterms = 6

    def _translate(self, atoms, **kwargs):

        return base.join(atoms, " |", _index)

    def _write_head(self, out, **kwargs):
        out.write(self.comment("MDAnalysis PyMol selection"))
        out.write(
            "select {name!s}, ".format(**kwargs) + self.continuation + "\n"
        )
