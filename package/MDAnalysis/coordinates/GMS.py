
import os
import errno
import re

from . import base
import MDAnalysis.lib.util as util
from MDAnalysis.lib.util import store_init_arguments


class GMSReader(base.ReaderBase):

    format = "GMS"

    units = {"time": "ps", "length": "Angstrom"}

    @store_init_arguments
    def __init__(self, outfilename, **kwargs):
        super(GMSReader, self).__init__(outfilename, **kwargs)

        self.outfile = util.anyopen(self.filename)

        self._n_atoms = None
        self._n_frames = None
        self._runtyp = None

        self.ts = self._Timestep(0)  # need for properties initial calculations

        self.runtyp
        if not self.runtyp in ["optimize", "surface"]:
            raise AttributeError("Wrong RUNTYP= " + self.runtyp)

        self.ts = self._Timestep(self.n_atoms, **self._ts_kwargs)
        self.n_frames

        self._read_next_timestep()

    @property
    def runtyp(self):
        pass


    @property
    def n_atoms(self):
        pass




    def _read_frame(self, frame):
        self.outfile.seek(self._offsets[frame])
        self.ts.frame = frame - 1  # gets +1'd in _read_next
        return self._read_next_timestep()

    def _read_next_timestep(self, ts=None):
        if ts is None:
            ts = self.ts
        if self.outfile is None:
            self.open_trajectory()
        x = []
        y = []
        z = []

        flag = 0
        counter = 0

        for line in self.outfile:
            if self.runtyp == "optimize":
                if (flag == 0) and (
                    re.match(r"^.NSERCH=.*", line) is not None
                ):
                    flag = 1
                    continue
                if (flag == 1) and (
                    re.match(r"^ COORDINATES OF ALL ATOMS ARE ", line)
                    is not None
                ):
                    flag = 2
                    continue
                if (flag == 2) and (re.match(r"^\s*-+\s*", line) is not None):
                    flag = 3
                    continue
                if flag == 3 and counter < self.n_atoms:
                    words = line.split()
                    x.append(float(words[2]))
                    y.append(float(words[3]))
                    z.append(float(words[4]))
                    counter += 1

            elif self.runtyp == "surface":
                if (flag == 0) and (
                    re.match(r"^.COORD 1=\s*([-]?[0-9]+\.[0-9]+).*", line)
                    is not None
                ):
                    flag = 1
                    continue
                if (flag == 1) and (
                    re.match(
                        r"^\s*HAS ENERGY VALUE\s*([-]?[0-9]+\.[0-9]+)\s*", line
                    )
                    is not None
                ):
                    flag = 3
                    continue
                if flag == 3 and counter < self.n_atoms:
                    words = line.split()
                    x.append(float(words[1]))
                    y.append(float(words[2]))
                    z.append(float(words[3]))
                    counter += 1

            if counter == self._n_atoms:
                ts._x[:] = (
                    x  # more efficient to do it this way to avoid re-creating the numpy arrays
                )
                ts._y[:] = y
                ts._z[:] = z
                ts.frame += 1
                return ts

        raise EOFError

    def _reopen(self):
        self.close()
        self.open_trajectory()

    def open_trajectory(self):
        if self.outfile is not None:
            raise IOError(
                errno.EALREADY, "GMS file already opened", self.filename
            )
        if not os.path.exists(self.filename):
            raise IOError(errno.ENOENT, "GMS file not found", self.filename)

        self.outfile = util.anyopen(self.filename)

        ts = self.ts
        ts.frame = -1
        return self.outfile

    def close(self):
        """Close out trajectory file if it was open."""
        if self.outfile is None:
            return
        self.outfile.close()
        self.outfile = None
