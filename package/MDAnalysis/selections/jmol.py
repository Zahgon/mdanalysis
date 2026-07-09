
from . import base


class SelectionWriter(base.SelectionWriterBase):
    format = ["Jmol", "spt"]
    ext = "spt"
    default_numterms = None
    commentfmt = "#"

    def _translate(self, atoms, **kwargs):

        return base.join(atoms, " ", _index)

    def _write_head(self, out, **kwargs):
        out.write("@~{name!s} ({{".format(**kwargs))

    def _write_tail(self, out, **kwargs):
        out.write("});")
