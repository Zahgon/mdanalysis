
import os
import numpy as np

from .base import TopologyReaderBase
from ..core.topology import Topology
from ..core.topologyattrs import (
    Atomtypes,
    Atomnames,
    Atomids,
    Angles,
    Bonds,
    Charges,
    Dihedrals,
    Impropers,
    Masses,
    Radii,
    Resids,
    Resnums,
    Resnames,
    Segids,
)

try:
    import gsd.hoomd
except ImportError:
    HAS_GSD = False
else:
    HAS_GSD = True


class GSDParser(TopologyReaderBase):

    format = "GSD"

    def __init__(self, filename):

        if not HAS_GSD:
            errmsg = (
                "GSDParser: To read a Topology from a Hoomd GSD "
                "file, please install gsd"
            )
            raise ImportError(errmsg)
        super(GSDParser, self).__init__(filename)

    def parse(self, **kwargs):
        """Parse Hoomd GSD file

        .. versionadded:: 0.17.0
        """
        attrs = {}

        with gsd.hoomd.open(self.filename, mode="r") as t:
            snap = t[0]

            natoms = snap.particles.N

            ptypes = snap.particles.types
            atypes = [ptypes[idx] for idx in snap.particles.typeid]
            if len(atypes) != natoms:
                raise IOError("Number of types does not equal natoms.")
            attrs["types"] = Atomtypes(np.array(atypes, dtype=object))

            p = snap.particles
            attrs["diameter"] = Radii(
                np.array(p.diameter / 2.0, dtype=np.float32)
            )
            attrs["mass"] = Masses(np.array(p.mass, dtype=np.float64))
            attrs["charge"] = Charges(np.array(p.charge, dtype=np.float32))

            for (
                attrname,
                attr,
            ) in (
                ("bonds", Bonds),
                ("angles", Angles),
                ("dihedrals", Dihedrals),
                ("impropers", Impropers),
            ):
                try:
                    val = getattr(snap, attrname)
                    vals = [tuple(b_instance) for b_instance in val.group]
                except:
                    vals = []
                attrs[attrname] = attr(vals)

            blist = snap.particles.body.astype(np.int64)
            bodies = np.unique(blist).astype(np.int32)
            if (blist < 0).any():
                m = blist.min()
                blist += abs(m)
            bodies = np.unique(blist).astype(np.int32)
            nbodies = bodies.size

        attrs = list(attrs.values())
        attrs.append(Atomnames(np.array(atypes, dtype=object)))
        attrs.append(Atomids(np.arange(natoms) + 1))
        attrs.append(Resids(bodies))
        attrs.append(Resnums(bodies))
        attrs.append(Resnames(bodies))
        attrs.append(Segids(np.array(["SYSTEM"], dtype=object)))

        top = Topology(natoms, nbodies, 1, attrs=attrs, atom_resindex=blist)

        return top
