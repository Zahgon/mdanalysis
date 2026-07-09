

from . import base


class SelectionWriter(base.SelectionWriterBase):
    format = ["CHARMM", "str"]
    ext = "str"
    continuation = "-"
    commentfmt = "! %s"
    default_numterms = (
        4  # be conservative because CHARMM only reads 72 columns
    )

    def _translate(self, atoms, **kwargs):

        return base.join(atoms, " .or.", _index)

    def _write_head(self, out, **kwargs):
        out.write(self.comment("MDAnalysis CHARMM selection"))
        out.write(
            "DEFINE {name!s} SELECT ".format(**kwargs)
            + self.continuation
            + "\n"
        )

    def _write_tail(self, out, **kwargs):
        out.write("END")
