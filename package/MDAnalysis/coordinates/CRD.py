

import itertools
import numpy as np
import warnings

from ..exceptions import NoDataError
from ..lib import util
from . import base


class CRDReader(base.SingleFrameReaderBase):

    format = "CRD"
    units = {"time": None, "length": "Angstrom"}

    def _read_first_frame(self):
        coords_list = []
        with util.openany(self.filename) as crdfile:
            extended = False
            natoms = 0
            for linenum, line in enumerate(crdfile):
                if line.strip().startswith("*") or line.strip() == "":
                    continue  # ignore TITLE and empty lines
                fields = line.split()
                if len(fields) <= 2:
                    natoms = int(fields[0])
                    extended = fields[-1] == "EXT"
                    continue
                try:
                    if extended:
                        coords_list.append(
                            np.array(line[45:100].split()[0:3], dtype=float)
                        )
                    else:
                        coords_list.append(
                            np.array(line[20:50].split()[0:3], dtype=float)
                        )
                except Exception:
                    errmsg = (
                        f"Check CRD format at line {linenum}: "
                        f"{line.rstrip()}"
                    )
                    raise ValueError(errmsg) from None

        self.n_atoms = len(coords_list)

        self.ts = self._Timestep.from_coordinates(
            np.array(coords_list), **self._ts_kwargs
        )
        self.ts.frame = 0  # 0-based frame number

        if self.n_atoms != natoms:
            raise ValueError(
                "Found %d coordinates in %r but the header claims that there "
                "should be %d coordinates."
                % (self.n_atoms, self.filename, natoms)
            )

    def Writer(self, filename, **kwargs):
        """Returns a CRDWriter for *filename*.

        Parameters
        ----------
        filename: str
            filename of the output CRD file

        Returns
        -------
        :class:`CRDWriter`

        """
        return CRDWriter(filename, **kwargs)


class CRDWriter(base.WriterBase):

    format = "CRD"
    units = {"time": None, "length": "Angstrom"}

    fmt = {
        "ATOM_EXT": (
            "{serial:10d}{totRes:10d}  {resname:<8.8s}  {name:<8.8s}"
            "{pos[0]:20.10f}{pos[1]:20.10f}{pos[2]:20.10f}  "
            "{chainID:<8.8s}  {resSeq:<8d}{tempfactor:20.10f}\n"
        ),
        "NUMATOMS_EXT": "{0:10d} EXT\n",
        "ATOM": (
            "{serial:5d}{totRes:5d} {resname:<4.4s} {name:<4.4s}"
            "{pos[0]:10.5f}{pos[1]:10.5f}{pos[2]:10.5f} "
            "{chainID:<4.4s} {resSeq:<4d}{tempfactor:10.5f}\n"
        ),
        "TITLE": "* FRAME {frame} FROM {where}\n",
        "NUMATOMS": "{0:5d}\n",
    }

    def __init__(self, filename, **kwargs):
        """
        Parameters
        ----------
        filename : str or :class:`~MDAnalysis.lib.util.NamedStream`
             name of the output file or a stream

        extended : bool (optional)
             By default, noextended CRD format is used [``False``].
             However, extended CRD format can be forced by
             specifying `extended` ``=True``. Note that the extended format
             is *always* used if the number of atoms exceeds 99,999, regardless
             of the setting of `extended`.

             .. versionadded:: 2.2.0
        """

        self.filename = util.filename(filename, ext="crd", keep=True)
        self.crd = None

        self.extended = kwargs.pop("extended", False)

    def write(self, selection, frame=None):
        """Write selection at current trajectory frame to file.

        Parameters
        ----------
        selection : AtomGroup
             group of atoms to be written
        frame : int (optional)
             Move the trajectory to frame `frame`; by default, write
             the current frame.

        """
        try:
            u = selection.universe
        except AttributeError:
            errmsg = "Input obj is neither an AtomGroup or Universe"
            raise TypeError(errmsg) from None

        if frame is not None:
            u.trajectory[frame]  # advance to frame
        else:
            try:
                frame = u.trajectory.ts.frame
            except AttributeError:
                frame = 0  # should catch cases when we are analyzing a single PDB (?)

        atoms = selection.atoms  # make sure to use atoms (Issue 46)
        coor = (
            atoms.positions
        )  # can write from selection == Universe (Issue 49)

        n_atoms = len(atoms)
        if self.extended or n_atoms > 99999:
            at_fmt = self.fmt["ATOM_EXT"]
            serial_len = 10
            resid_len = 8
            totres_len = 10
        else:
            at_fmt = self.fmt["ATOM"]
            serial_len = 5
            resid_len = 4
            totres_len = 5

        attrs = {}
        missing_topology = []
        for attr, default in (
            ("resnames", itertools.cycle(("UNK",))),
            ("resids", np.ones(n_atoms, dtype=int)),
            ("names", itertools.cycle(("X",))),
            ("tempfactors", itertools.cycle((0.0,))),
        ):
            try:
                attrs[attr] = getattr(atoms, attr)
            except (NoDataError, AttributeError):
                attrs[attr] = default
                missing_topology.append(attr)
        try:
            attrs["chainIDs"] = atoms.chainIDs
        except (NoDataError, AttributeError):
            try:
                attrs["chainIDs"] = atoms.segids
            except (NoDataError, AttributeError):
                attrs["chainIDs"] = itertools.cycle(("",))
                missing_topology.append(attr)
        if missing_topology:
            warnings.warn(
                "Supplied AtomGroup was missing the following attributes: "
                "{miss}. These will be written with default values. "
                "".format(miss=", ".join(missing_topology))
            )

        with util.openany(self.filename, "wt") as crd:
            crd.write(
                self.fmt["TITLE"].format(
                    frame=frame, where=u.trajectory.filename
                )
            )
            crd.write("*\n")

            if self.extended or n_atoms > 99999:
                crd.write(self.fmt["NUMATOMS_EXT"].format(n_atoms))
            else:
                crd.write(self.fmt["NUMATOMS"].format(n_atoms))


            current_resid = 1
            resids = attrs["resids"]
            for i, pos, resname, name, chainID, resid, tempfactor in zip(
                range(n_atoms),
                coor,
                attrs["resnames"],
                attrs["names"],
                attrs["chainIDs"],
                attrs["resids"],
                attrs["tempfactors"],
            ):
                if not i == 0 and resids[i] != resids[i - 1]:
                    current_resid += 1

                serial = util.ltruncate_int(i + 1, serial_len)
                resid = util.ltruncate_int(resid, resid_len)
                current_resid = util.ltruncate_int(current_resid, totres_len)

                crd.write(
                    at_fmt.format(
                        serial=serial,
                        totRes=current_resid,
                        resname=resname,
                        name=name,
                        pos=pos,
                        chainID=chainID,
                        resSeq=resid,
                        tempfactor=tempfactor,
                    )
                )
