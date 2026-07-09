

import os
import numpy as np

from ..core.groups import requires
from ..lib import util, mdamath, distances
from ..lib.util import cached, store_init_arguments
from . import DCD
from .. import units
from ..topology.LAMMPSParser import DATAParser
from ..exceptions import NoDataError
from . import base
import warnings

btype_sections = {
    "bond": "Bonds",
    "angle": "Angles",
    "dihedral": "Dihedrals",
    "improper": "Impropers",
}


class DCDWriter(DCD.DCDWriter):

    format = "LAMMPS"
    multiframe = True
    flavor = "LAMMPS"

    def __init__(self, *args, **kwargs):
        self.units = {
            "time": "fs",
            "length": "Angstrom",
        }  # must be instance level
        self.units["time"] = kwargs.pop("timeunit", self.units["time"])
        self.units["length"] = kwargs.pop("lengthunit", self.units["length"])
        for unit_type, unit in self.units.items():
            try:
                if units.unit_types[unit] != unit_type:
                    raise TypeError(
                        f"LAMMPS DCDWriter: wrong unit {unit} for "
                        f"unit type {unit_type}"
                    )
            except KeyError:
                errmsg = f"LAMMPS DCDWriter: unknown unit {unit}"
                raise ValueError(errmsg) from None
        super(DCDWriter, self).__init__(*args, **kwargs)


class DCDReader(DCD.DCDReader):

    format = "LAMMPS"
    flavor = "LAMMPS"

    @store_init_arguments
    def __init__(self, dcdfilename, **kwargs):
        self.units = {
            "time": "fs",
            "length": "Angstrom",
        }  # must be instance level
        self.units["time"] = kwargs.pop("timeunit", self.units["time"])
        self.units["length"] = kwargs.pop("lengthunit", self.units["length"])
        for unit_type, unit in self.units.items():
            try:
                if units.unit_types[unit] != unit_type:
                    raise TypeError(
                        f"LAMMPS DCDReader: wrong unit {unit} for "
                        f"unit type {unit_type}"
                    )
            except KeyError:
                raise ValueError(f"LAMMPS DCDReader: unknown unit {unit}")
        super(DCDReader, self).__init__(dcdfilename, **kwargs)


class DATAReader(base.SingleFrameReaderBase):

    format = "DATA"
    units = {"time": None, "length": "Angstrom", "velocity": "Angstrom/fs"}

    @store_init_arguments
    def __init__(self, filename, **kwargs):
        n_atoms = kwargs.pop("n_atoms", None)
        if n_atoms is None:  # this should be done by parsing DATA first
            raise ValueError("DATAReader requires n_atoms keyword")
        self.atom_style = kwargs.pop("atom_style", None)
        super(DATAReader, self).__init__(filename, n_atoms=n_atoms, **kwargs)

    def _read_first_frame(self):
        with DATAParser(self.filename) as p:
            self.ts = p.read_DATA_timestep(
                self.n_atoms, self._Timestep, self._ts_kwargs, self.atom_style
            )

        self.ts.frame = 0
        if self.convert_units:
            self.convert_pos_from_native(self.ts._pos)  # in-place !
            try:
                self.convert_velocities_from_native(
                    self.ts._velocities
                )  # in-place !
            except AttributeError:
                pass


class DATAWriter(base.WriterBase):

    format = "DATA"

    def __init__(self, filename, convert_units=True, **kwargs):
        """Set up a DATAWriter

        Parameters
        ----------
        filename : str
            output filename
        convert_units : bool, optional
            units are converted to the MDAnalysis base format; [``True``]
        """
        self.filename = util.filename(filename, ext="data", keep=True)

        self.convert_units = convert_units

        self.units = {"time": "fs", "length": "Angstrom"}
        self.units["length"] = kwargs.pop("lengthunit", self.units["length"])
        self.units["time"] = kwargs.pop("timeunit", self.units["time"])
        self.units["velocity"] = kwargs.pop(
            "velocityunit", self.units["length"] + "/" + self.units["time"]
        )

    def _write_atoms(self, atoms, data):
        self.f.write("\n")
        self.f.write("Atoms\n")
        self.f.write("\n")

        try:
            charges = atoms.charges
        except (NoDataError, AttributeError):
            has_charges = False
        else:
            has_charges = True

        indices = atoms.indices + 1
        types = atoms.types.astype(np.int32)

        moltags = data.get("molecule_tag", np.zeros(len(atoms), dtype=int))

        if self.convert_units:
            coordinates = self.convert_pos_to_native(
                atoms.positions, inplace=False
            )

        if has_charges:
            for index, moltag, atype, charge, coords in zip(
                indices, moltags, types, charges, coordinates
            ):
                x, y, z = coords
                self.f.write(
                    f"{index:d} {moltag:d} {atype:d} {charge:f}"
                    f" {x:.10f} {y:.10f} {z:.10f}\n"
                )
        else:
            for index, moltag, atype, coords in zip(
                indices, moltags, types, coordinates
            ):
                x, y, z = coords
                self.f.write(
                    f"{index:d} {moltag:d} {atype:d} {x:.10f} {y:.10f} {z:.10f}\n"
                )

    def _write_velocities(self, atoms):
        self.f.write("\n")
        self.f.write("Velocities\n")
        self.f.write("\n")
        indices = atoms.indices + 1
        velocities = self.convert_velocities_to_native(
            atoms.velocities, inplace=False
        )
        for index, vel in zip(indices, velocities):
            self.f.write(
                "{i:d} {x:.10f} {y:.10f} {z:.10f}\n".format(
                    i=index, x=vel[0], y=vel[1], z=vel[2]
                )
            )

    def _write_masses(self, atoms):
        self.f.write("\n")
        self.f.write("Masses\n")
        self.f.write("\n")
        mass_dict = {}
        max_type = max(atoms.types.astype(np.int32))
        for atype in range(1, max_type + 1):
            masses = set(
                atoms.universe.atoms.select_atoms(
                    "type {:d}".format(atype)
                ).masses
            )
            if len(masses) == 0:
                mass_dict[atype] = 1.0
            else:
                mass_dict[atype] = masses.pop()
            if masses:
                raise ValueError(
                    "LAMMPS DATAWriter: to write data file, "
                    + "atoms with same type must have same mass"
                )
        for atype, mass in mass_dict.items():
            self.f.write("{:d} {:f}\n".format(atype, mass))

    def _write_bonds(self, bonds):
        self.f.write("\n")
        self.f.write("{}\n".format(btype_sections[bonds.btype]))
        self.f.write("\n")
        for bond, i in zip(bonds, range(1, len(bonds) + 1)):
            try:
                self.f.write(
                    "{:d} {:d} ".format(i, int(bond.type))
                    + " ".join((bond.atoms.indices + 1).astype(str))
                    + "\n"
                )
            except TypeError:
                errmsg = (
                    f"LAMMPS DATAWriter: Trying to write bond, but bond "
                    f"type {bond.type} is not numerical."
                )
                raise TypeError(errmsg) from None

    def _write_dimensions(self, dimensions):
        """Convert dimensions to triclinic vectors, convert lengths to native
        units and then write the dimensions section
        """
        if self.convert_units:
            triv = self.convert_pos_to_native(
                mdamath.triclinic_vectors(dimensions), inplace=False
            )
        self.f.write("\n")
        self.f.write("{:f} {:f} xlo xhi\n".format(0.0, triv[0][0]))
        self.f.write("{:f} {:f} ylo yhi\n".format(0.0, triv[1][1]))
        self.f.write("{:f} {:f} zlo zhi\n".format(0.0, triv[2][2]))
        if any([triv[1][0], triv[2][0], triv[2][1]]):
            self.f.write(
                "{xy:f} {xz:f} {yz:f} xy xz yz\n".format(
                    xy=triv[1][0], xz=triv[2][0], yz=triv[2][1]
                )
            )
        self.f.write("\n")

    @requires("types", "masses")
    def write(self, selection, frame=None):
        """Write selection at current trajectory frame to file.

        The sections for Atoms, Masses, Velocities, Bonds, Angles,
        Dihedrals, and Impropers (if these are defined) are
        written. The Atoms section is written in the "full" sub-style
        if charges are available or "molecular" sub-style if they are
        not. Molecule id in atoms section is set to to 0.

        No other sections are written to the DATA file.
        As of this writing, other sections are not parsed into the topology
        by the :class:`DATAReader`.

        Note
        ----
        If the selection includes a partial fragment, then only the bonds,
        angles, etc. whose atoms are contained within the selection will be
        included.

        Parameters
        ----------
        selection : AtomGroup or Universe
            MDAnalysis AtomGroup (selection or Universe.atoms) or also Universe
        frame : int (optional)
            optionally move to frame number `frame`

        """
        u = selection.universe
        if frame is not None:
            u.trajectory[frame]
        else:
            frame = u.trajectory.ts.frame

        atoms = selection.atoms

        try:
            atoms.types.astype(np.int32)
        except ValueError:
            errmsg = (
                "LAMMPS.DATAWriter: atom types must be convertible to "
                "integers"
            )
            raise ValueError(errmsg) from None

        try:
            velocities = atoms.velocities
        except (NoDataError, AttributeError):
            has_velocities = False
        else:
            has_velocities = True

        features = {}
        with util.openany(self.filename, "wt") as self.f:
            self.f.write("LAMMPS data file via MDAnalysis\n")
            self.f.write("\n")
            self.f.write("{:>12d}  atoms\n".format(len(atoms)))

            attrs = [
                ("bond", "bonds"),
                ("angle", "angles"),
                ("dihedral", "dihedrals"),
                ("improper", "impropers"),
            ]

            for btype, attr_name in attrs:
                features[btype] = atoms.__getattribute__(attr_name)
                self.f.write(
                    "{:>12d}  {}\n".format(len(features[btype]), attr_name)
                )
                features[btype] = features[btype].atomgroup_intersection(
                    atoms, strict=True
                )

            self.f.write("\n")
            self.f.write(
                "{:>12d}  atom types\n".format(
                    max(atoms.types.astype(np.int32))
                )
            )

            for btype, attr in features.items():
                self.f.write(
                    "{:>12d}  {} types\n".format(len(attr.types()), btype)
                )

            self._write_dimensions(atoms.dimensions)

            self._write_masses(atoms)
            self._write_atoms(atoms, u.trajectory.ts.data)
            for attr in features.values():
                if attr is None or len(attr) == 0:
                    continue
                self._write_bonds(attr)

            if has_velocities:
                self._write_velocities(atoms)


class DumpReader(base.ReaderBase):

    format = "LAMMPSDUMP"
    _conventions = [
        "auto",
        "unscaled",
        "scaled",
        "unwrapped",
        "scaled_unwrapped",
    ]

    _coordtype_column_names = {
        "unscaled": ["x", "y", "z"],
        "scaled": ["xs", "ys", "zs"],
        "unwrapped": ["xu", "yu", "zu"],
        "scaled_unwrapped": ["xsu", "ysu", "zsu"],
    }

    _parsable_columns = ["id", "vx", "vy", "vz", "fx", "fy", "fz"]
    for key in _coordtype_column_names.keys():
        _parsable_columns += _coordtype_column_names[key]

    @store_init_arguments
    def __init__(
        self,
        filename,
        lammps_coordinate_convention="auto",
        unwrap_images=False,
        additional_columns=None,
        **kwargs,
    ):
        super(DumpReader, self).__init__(filename, **kwargs)

        root, ext = os.path.splitext(self.filename)
        if lammps_coordinate_convention in self._conventions:
            self.lammps_coordinate_convention = lammps_coordinate_convention
        else:
            option_string = "'" + "', '".join(self._conventions) + "'"
            raise ValueError(
                "lammps_coordinate_convention="
                f"'{lammps_coordinate_convention}'"
                " is not a valid option. "
                f"Please choose one of {option_string}"
            )

        self._unwrap = unwrap_images

        if (
            util.iterable(additional_columns)
            or additional_columns is None
            or additional_columns is True
        ):
            self._additional_columns = additional_columns
        else:
            raise ValueError(
                f"additional_columns={additional_columns} "
                "is not a valid option. Please provide an "
                "iterable containing the additional"
                "column headers."
            )

        self._cache = {}

        self._reopen()

        self._read_next_timestep()

    def _reopen(self):
        self.close()
        self._file = util.anyopen(self.filename)
        self.ts = self._Timestep(self.n_atoms, **self._ts_kwargs)
        self.ts.frame = -1



    def close(self):
        if hasattr(self, "_file"):
            self._file.close()

    def _read_frame(self, frame):
        self._file.seek(self._offsets[frame])
        self.ts.frame = frame - 1  # gets +1'd in next

        return self._read_next_timestep()

    def _read_next_timestep(self):
        f = self._file
        ts = self.ts
        ts.frame += 1
        if ts.frame >= len(self):
            raise EOFError

        f.readline()  # ITEM TIMESTEP
        step_num = int(f.readline())
        ts.data["step"] = step_num
        ts.data["time"] = step_num * ts.dt

        f.readline()  # ITEM NUMBER OF ATOMS
        n_atoms = int(f.readline())
        if n_atoms != self.n_atoms:
            raise ValueError(
                "Number of atoms in trajectory changed "
                "this is not supported in MDAnalysis"
            )

        triclinic = len(f.readline().split()) == 9  # ITEM BOX BOUNDS
        if triclinic:
            xlo_bound, xhi_bound, xy = map(float, f.readline().split())
            ylo_bound, yhi_bound, xz = map(float, f.readline().split())
            zlo, zhi, yz = map(float, f.readline().split())

            xlo = xlo_bound - min(0.0, xy, xz, xy + xz)
            xhi = xhi_bound - max(0.0, xy, xz, xy + xz)
            ylo = ylo_bound - min(0.0, yz)
            yhi = yhi_bound - max(0.0, yz)

            box = np.zeros((3, 3), dtype=np.float64)
            box[0] = xhi - xlo, 0.0, 0.0
            box[1] = xy, yhi - ylo, 0.0
            box[2] = xz, yz, zhi - zlo

            xlen, ylen, zlen, alpha, beta, gamma = mdamath.triclinic_box(*box)
        else:
            xlo, xhi = map(float, f.readline().split())
            ylo, yhi = map(float, f.readline().split())
            zlo, zhi = map(float, f.readline().split())
            xlen = xhi - xlo
            ylen = yhi - ylo
            zlen = zhi - zlo
            alpha = beta = gamma = 90.0
        ts.dimensions = xlen, ylen, zlen, alpha, beta, gamma

        indices = np.zeros(self.n_atoms, dtype=int)

        atomline = f.readline()  # ITEM ATOMS etc
        attrs = atomline.split()[2:]  # attributes on coordinate line
        attr_to_col_ix = {x: i for i, x in enumerate(attrs)}
        convention_to_col_ix = {}
        for cv_name, cv_col_names in self._coordtype_column_names.items():
            try:
                convention_to_col_ix[cv_name] = [
                    attr_to_col_ix[x] for x in cv_col_names
                ]
            except KeyError:
                pass

        if self._unwrap:
            try:
                image_cols = [attr_to_col_ix[x] for x in ["ix", "iy", "iz"]]
            except:
                raise ValueError(
                    "Trajectory must have image flag in order " "to unwrap."
                )

        self._has_vels = all(x in attr_to_col_ix for x in ["vx", "vy", "vz"])
        if self._has_vels:
            ts.has_velocities = True
            vel_cols = [attr_to_col_ix[x] for x in ["vx", "vy", "vz"]]
        self._has_forces = all(x in attr_to_col_ix for x in ["fx", "fy", "fz"])
        if self._has_forces:
            ts.has_forces = True
            force_cols = [attr_to_col_ix[x] for x in ["fx", "fy", "fz"]]

        if self.lammps_coordinate_convention == "auto":
            try:
                self.lammps_coordinate_convention = list(convention_to_col_ix)[
                    0
                ]
            except IndexError:
                raise ValueError("No coordinate information detected")
        elif not self.lammps_coordinate_convention in convention_to_col_ix:
            raise ValueError(
                "No coordinates following convention "
                f"{self.lammps_coordinate_convention} found in timestep"
            )

        coord_cols = convention_to_col_ix[self.lammps_coordinate_convention]
        if self._unwrap:
            coord_cols.extend(image_cols)

        ids = "id" in attr_to_col_ix

        if self._additional_columns is True:
            additional_keys = set(attrs).difference(self._parsable_columns)
        elif self._additional_columns:
            if not all([key in attrs for key in self._additional_columns]):
                warnings.warn(
                    "Some of the additional columns are not present "
                    "in the file, they will be ignored"
                )
            additional_keys = [
                key for key in self._additional_columns if key in attrs
            ]
        else:
            additional_keys = []
        for key in additional_keys:
            ts.data[key] = np.empty(self.n_atoms)

        for i in range(self.n_atoms):
            fields = f.readline().split()
            if ids:
                indices[i] = fields[attr_to_col_ix["id"]]
            coords = np.array(
                [fields[dim] for dim in coord_cols], dtype=np.float32
            )

            if self._unwrap:
                images = coords[3:]
                coords = coords[:3]
                coords += images * ts.dimensions[:3]
            else:
                coords = coords[:3]
            ts.positions[i] = coords

            if self._has_vels:
                ts.velocities[i] = [fields[dim] for dim in vel_cols]
            if self._has_forces:
                ts.forces[i] = [fields[dim] for dim in force_cols]

            for attribute_key in additional_keys:
                ts.data[attribute_key][i] = fields[
                    attr_to_col_ix[attribute_key]
                ]

        order = np.argsort(indices)
        ts.positions = ts.positions[order]
        if self._has_vels:
            ts.velocities = ts.velocities[order]
        if self._has_forces:
            ts.forces = ts.forces[order]

        for attribute_key in additional_keys:
            ts.data[attribute_key] = ts.data[attribute_key][order]

        if self.lammps_coordinate_convention.startswith("scaled"):
            ts.positions = distances.transform_StoR(
                ts.positions, ts.dimensions
            )
        ts.positions -= np.array([xlo, ylo, zlo])[None, :]

        return ts
