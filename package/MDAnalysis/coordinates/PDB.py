

from io import StringIO, BytesIO
import os
import errno
import itertools
import textwrap
import warnings
import logging
import collections
import numpy as np
import functools

from ..lib import util
from ..lib.util import store_init_arguments
from . import base
from .timestep import Timestep
from ..exceptions import NoDataError


logger = logging.getLogger("MDAnalysis.coordinates.PBD")

Pair = collections.namedtuple("Atom", "resname name")


class PDBReader(base.ReaderBase):

    format = ["PDB", "ENT"]
    units = {"time": None, "length": "Angstrom"}

    @store_init_arguments
    def __init__(self, filename, **kwargs):
        """Read coordinates from *filename*.

        *filename* can be a gzipped or bzip2ed compressed PDB file.

        If the pdb file contains multiple MODEL records then it is
        read as a trajectory where the MODEL numbers correspond to
        frame numbers.
        """
        super(PDBReader, self).__init__(filename, **kwargs)

        try:
            self.n_atoms = kwargs["n_atoms"]
        except KeyError:
            from MDAnalysis.topology import PDBParser

            with PDBParser.PDBParser(self.filename) as p:
                top = p.parse()
            self.n_atoms = top.n_atoms

        self.model_offset = kwargs.pop("model_offset", 0)
        header = ""
        title = []
        compound = []
        remarks = []

        self.ts = self._Timestep(self.n_atoms, **self._ts_kwargs)

        models = []
        crysts = []

        if isinstance(filename, util.NamedStream) and isinstance(
            filename.stream, StringIO
        ):
            filename.stream = BytesIO(filename.stream.getvalue().encode())

        pdbfile = self._pdbfile = util.anyopen(filename, "rb")

        line = "magical"
        while line:
            line = pdbfile.readline()

            if line[:5] == b"MODEL":
                models.append(pdbfile.tell())
            elif line[:5] == b"CRYST":
                crysts.append(pdbfile.tell() - len(line))
            elif line[:6] == b"HEADER":
                header = line[10:66].strip().decode()
            elif line[:5] == b"TITLE":
                title.append(line[8:80].strip().decode())
            elif line[:6] == b"COMPND":
                compound.append(line[7:80].strip().decode())
            elif line[:6] == b"REMARK":
                remarks.append(line[6:].strip().decode())

        end = pdbfile.tell()  # where the file ends

        self.header = header
        self.title = title
        self.compound = compound
        self.remarks = remarks

        if not models:
            models.append(0)
        if len(crysts) == len(models):
            offsets = [min(a, b) for a, b in zip(models, crysts)]
        else:
            offsets = models
        self._start_offsets = offsets
        self._stop_offsets = offsets[1:] + [end]
        self.n_frames = len(offsets)

        self._read_frame(0)

    def Writer(self, filename, **kwargs):
        """Returns a PDBWriter for *filename*.

        Parameters
        ----------
        filename : str
            filename of the output PDB file

        Returns
        -------
        :class:`PDBWriter`

        """
        kwargs.setdefault("multiframe", self.n_frames > 1)
        return PDBWriter(filename, **kwargs)

    def _reopen(self):
        self.close()
        self._pdbfile = util.anyopen(self.filename, "rb")
        self.ts.frame = -1

    def _read_next_timestep(self, ts=None):
        if ts is None:
            ts = self.ts
        else:
            raise NotImplementedError("PDBReader cannot assign to a timestep")
        frame = self.frame + 1
        return self._read_frame(frame)

    def _read_frame(self, frame):
        """
        Read frame from PDB file.

        Notes
        -----
        When the CRYST1_ record has unitary values (cubic box with sides of
        1 Å), cell dimensions are considered fictitious. An user warning is
        raised and cell dimensions are set to
        :code:`np.zeros(6)` (see Issue #2698)


        .. versionchanged:: 1.0.0
           Raise user warning for CRYST1_ record with unitary valuse
           (cubic box with sides of 1 Å) and do not set cell dimensions.
        .. versionchanged:: 2.5.0
           When seen, `ts.data` is populated with tempfactor information at
           each frame read. If any atom has a non-parsable (i.e. non float)
           value in the tempfactor field, the entry is left as `1.0`.
        """
        try:
            start = self._start_offsets[frame]
            stop = self._stop_offsets[frame]
        except IndexError:  # out of range of known frames
            raise IOError from None

        pos = 0
        occupancy = np.zeros(self.n_atoms)
        tempfactor = np.ones(self.n_atoms)
        saw_tempfactor = False

        self._pdbfile.seek(start)
        chunk = self._pdbfile.read(stop - start).decode()

        tmp_buf = []
        for line in chunk.splitlines():
            if line[:6] in ("ATOM  ", "HETATM"):
                tmp_buf.append([line[30:38], line[38:46], line[46:54]])
                try:
                    occupancy[pos] = line[54:60]
                except ValueError:
                    pass
                try:
                    tempfactor[pos] = line[60:66]
                except ValueError:
                    pass
                else:
                    saw_tempfactor = True
                pos += 1
            elif line[:6] == "CRYST1":
                try:
                    cell_dims = np.array(
                        [
                            line[6:15],
                            line[15:24],
                            line[24:33],
                            line[33:40],
                            line[40:47],
                            line[47:54],
                        ],
                        dtype=np.float32,
                    )
                except ValueError:
                    warnings.warn(
                        "Failed to read CRYST1 record, "
                        "possibly invalid PDB file, got:\n{}"
                        "".format(line)
                    )
                    self.ts.dimensions = None
                else:
                    if np.allclose(
                        cell_dims, np.array([1.0, 1.0, 1.0, 90.0, 90.0, 90.0])
                    ):
                        warnings.warn(
                            "1 A^3 CRYST1 record,"
                            " this is usually a placeholder."
                            " Unit cell dimensions will be set to None."
                        )
                        self.ts.dimensions = None
                    else:
                        self.ts.dimensions = cell_dims

        if pos != self.n_atoms:
            raise ValueError(
                "Inconsistency in file '{}': The number of atoms "
                "({}) in trajectory frame {} differs from the "
                "number of atoms ({}) in the corresponding "
                "topology.\nTrajectories with varying numbers of "
                "atoms are currently not supported."
                "".format(self.filename, pos, frame, self.n_atoms)
            )

        self.ts.positions = tmp_buf

        if self.convert_units:
            self.convert_pos_from_native(self.ts._pos)
            if not self.ts.dimensions is None:
                self.convert_pos_from_native(self.ts.dimensions[:3])
        self.ts.frame = frame
        self.ts.data["occupancy"] = occupancy
        if saw_tempfactor:
            self.ts.data["tempfactor"] = tempfactor

        return self.ts

    def close(self):
        self._pdbfile.close()


class PDBWriter(base.WriterBase):

    fmt = {
        "ATOM": (
            "ATOM  {serial:5d} {name:<4s}{altLoc:<1s}{resName:<4s}"
            "{chainID:1s}{resSeq:4d}{iCode:1s}"
            "   {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}{occupancy:6.2f}"
            "{tempFactor:6.2f}      {segID:<4s}{element:>2s}{charge:2s}\n"
        ),
        "HETATM": (
            "HETATM{serial:5d} {name:<4s}{altLoc:<1s}{resName:<4s}"
            "{chainID:1s}{resSeq:4d}{iCode:1s}"
            "   {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}{occupancy:6.2f}"
            "{tempFactor:6.2f}      {segID:<4s}{element:>2s}{charge:2s}\n"
        ),
        "REMARK": "REMARK     {0}\n",
        "COMPND": "COMPND    {0}\n",
        "HEADER": "HEADER    {0}\n",
        "TITLE": "TITLE     {0}\n",
        "MODEL": "MODEL     {0:>4d}\n",
        "NUMMDL": "NUMMDL    {0:5d}\n",
        "ENDMDL": "ENDMDL\n",
        "END": "END\n",
        "CRYST1": (
            "CRYST1{box[0]:9.3f}{box[1]:9.3f}{box[2]:9.3f}"
            "{ang[0]:7.2f}{ang[1]:7.2f}{ang[2]:7.2f} "
            "{spacegroup:<11s}{zvalue:4d}\n"
        ),
        "CONECT": "CONECT{0}\n",
    }
    format = ["PDB", "ENT"]
    units = {"time": None, "length": "Angstrom"}
    pdb_coor_limits = {"min": -999.9995, "max": 9999.9995}
    remark_max_length = 66
    multiframe = False

    ions = (
        "FE",
        "AS",
        "ZN",
        "MG",
        "MN",
        "CO",
        "BR",
        "CU",
        "TA",
        "MO",
        "AL",
        "BE",
        "SE",
        "PT",
        "EU",
        "NI",
        "IR",
        "RH",
        "AU",
        "GD",
        "RU",
    )
    special_hg = ("CMH", "EMC", "MBO", "MMC", "HGB", "BE7", "PMB")
    special_cl = (
        "0QE",
        "CPT",
        "DCE",
        "EAA",
        "IMN",
        "OCZ",
        "OMY",
        "OMZ",
        "UN9",
        "1N1",
        "2T8",
        "393",
        "3MY",
        "BMU",
        "CLM",
        "CP6",
        "DB8",
        "DIF",
        "EFZ",
        "LUR",
        "RDC",
        "UCL",
        "XMM",
        "HLT",
        "IRE",
        "LCP",
        "PCI",
        "VGH",
    )
    include_pairs = (Pair("OEC", "CA1"), Pair("PLL", "PD"), Pair("OEX", "CA1"))
    exclude_pairs = (
        Pair("C14", "C14"),
        Pair("C15", "C15"),
        Pair("F9F", "F9F"),
        Pair("OAN", "OAN"),
        Pair("BLM", "NI"),
        Pair("BZG", "CO"),
        Pair("BZG", "NI"),
        Pair("VNL", "CO1"),
        Pair("VNL", "CO2"),
        Pair("PF5", "FE1"),
        Pair("PF5", "FE2"),
        Pair("UNL", "UNL"),
    )

    def __init__(
        self,
        filename,
        bonds="conect",
        n_atoms=None,
        start=0,
        step=1,
        remarks="Created by PDBWriter",
        convert_units=True,
        multiframe=None,
        reindex=True,
    ):
        """Create a new PDBWriter

        Parameters
        ----------
        filename: str
           name of output file
        start: int (optional)
           starting timestep (the first frame will have MODEL number `start` + 1
           because the PDB standard prescribes MODEL numbers starting at 1)
        step: int (optional)
           skip between subsequent timesteps
        remarks: str (optional)
           comments to annotate pdb file (added to the *TITLE* record); note that
           any remarks from the trajectory that serves as input are
           written to REMARK records with lines longer than :attr:`remark_max_length` (66
           characters) being wrapped.
        convert_units: bool (optional)
           units are converted to the MDAnalysis base format; [``True``]
        bonds : {"conect", "all", None} (optional)
           If set to "conect", then only write those bonds that were already
           defined in an input PDB file as PDB CONECT_ record. If set to "all",
           write all bonds (including guessed ones) to the file. ``None`` does
           not write any bonds. The default is "conect".
        multiframe: bool (optional)
           ``False``: write a single frame to the file; ``True``: create a
           multi frame PDB file in which frames are written as MODEL_ ... ENDMDL_
           records. If ``None``, then the class default is chosen.    [``None``]
        reindex: bool (optional)
            If ``True`` (default), the atom serial is set to be consecutive
            numbers starting at 1. Else, use the atom id.

        """


        self.filename = filename
        self.convert_units = convert_units
        self._multiframe = (
            self.multiframe if multiframe is None else multiframe
        )
        self.bonds = bonds
        self._reindex = reindex

        if start < 0:
            raise ValueError("'Start' must be a positive value")

        self.start = self.frames_written = start
        self.step = step
        self.remarks = remarks

        self.pdbfile = util.anyopen(self.filename, "wt")  # open file on init
        self.has_END = False
        self.first_frame_done = False

    def close(self):
        """
        Close PDB file and write CONECT and END record


        .. versionchanged:: 2.0.0
           CONECT_ record written just before END_ record
        """
        if hasattr(self, "pdbfile") and self.pdbfile is not None:
            if not self.has_END:
                self._write_pdb_bonds()
                self.END()
            else:
                logger.warning(
                    "END record has already been written"
                    " before the final closing of the file"
                )
            self.pdbfile.close()
        self.pdbfile = None

    def _write_pdb_title(self):
        if self._multiframe:
            self.TITLE(
                "MDANALYSIS FRAMES FROM {0:d}, STEP {1:d}: {2!s}"
                "".format(self.start, self.step, self.remarks)
            )
        else:
            self.TITLE(
                "MDANALYSIS FRAME {0:d}: {1!s}"
                "".format(self.start, self.remarks)
            )

    def _write_pdb_header(self):
        """
        Write PDB header.

        The HEADER_ record is set to :code: `trajectory.header`.
        The TITLE_ record explicitly mentions MDAnalysis and contains
        information about trajectory frame(s).
        The COMPND_ record is set to :code:`trajectory.compound`.
        The REMARKS_ records are set to :code:`u.trajectory.remarks`
        The CRYST1_ record specifies the unit cell. This record is set to
        unitary values (cubic box with sides of 1 Å) if unit cell dimensions
        are not set.

        .. versionchanged: 1.0.0
           Fix writing of PDB file without unit cell dimensions (Issue #2679).
           If cell dimensions are not found, unitary values (cubic box with
           sides of 1 Å) are used (PDB standard for CRYST1_).
        """

        if self.first_frame_done is True:
            return

        self.first_frame_done = True
        u = self.obj.universe
        self.HEADER(u.trajectory)

        self._write_pdb_title()

        self.COMPND(u.trajectory)
        try:
            remarks = []
            for line in util.asiterable(u.trajectory.remarks):
                remarks.extend(textwrap.wrap(line, self.remark_max_length))
            self.REMARK(*remarks)
        except AttributeError:
            pass

        if u.trajectory.ts.dimensions is None:
            self.CRYST1(np.array([1.0, 1.0, 1.0, 90.0, 90.0, 90.0]))

            self.REMARK(
                "285 UNITARY VALUES FOR THE UNIT CELL AUTOMATICALLY SET"
            )
            self.REMARK(
                "285 BY MDANALYSIS PDBWRITER BECAUSE UNIT CELL INFORMATION"
            )
            self.REMARK("285 WAS MISSING.")
            self.REMARK("285 PROTEIN DATA BANK CONVENTIONS REQUIRE THAT")
            self.REMARK("285 CRYST1 RECORD IS INCLUDED, BUT THE VALUES ON")
            self.REMARK("285 THIS RECORD ARE MEANINGLESS.")

            warnings.warn(
                "Unit cell dimensions not found. "
                "CRYST1 record set to unitary values."
            )
        else:
            self.CRYST1(self.convert_dimensions_to_unitcell(u.trajectory.ts))

    def _check_pdb_coordinates(self):
        """Check if the coordinate values fall within the range allowed for PDB files.

        Deletes the output file if this is the first frame or if frames have
        already been written (in multi-frame mode) adds a REMARK instead of the
        coordinates and closes the file.

        Raises
        ------
        ValueError
            if the coordinates fail the check.

        .. versionchanged: 1.0.0
            Check if :attr:`filename` is `StringIO` when attempting to remove
            a PDB file with invalid coordinates (Issue #2512)
        """
        atoms = self.obj.atoms  # make sure to use atoms (Issue 46)
        coor = atoms.positions

        if self.has_valid_coordinates(self.pdb_coor_limits, coor):
            return True
        if self.frames_written > 1:
            self.REMARK(
                "Incomplete multi-frame trajectory.",
                "Coordinates for the current frame cannot be "
                "represented in the PDB format.",
            )
            self.close()
        else:
            self.close()
            try:
                os.remove(self.filename)
            except OSError as err:
                if err.errno == errno.ENOENT:
                    pass
                else:
                    raise
            except TypeError:
                if isinstance(self.filename, StringIO):
                    pass
                else:
                    raise

        raise ValueError(
            "PDB files must have coordinate values between "
            "{0:.3f} and {1:.3f} Angstroem: file writing was "
            "aborted.".format(
                self.pdb_coor_limits["min"], self.pdb_coor_limits["max"]
            )
        )

    def _write_pdb_bonds(self):
        """Writes out all the bond records"""
        if self.bonds is None:
            return

        if (
            not hasattr(self, "obj")
            or not self.obj
            or not hasattr(self.obj.universe, "bonds")
        ):
            return

        bondset = set(itertools.chain(*(a.bonds for a in self.obj.atoms)))
        if self._reindex:
            index_attribute = "index"
            mapping = {
                index: i
                for i, index in enumerate(self.obj.atoms.indices, start=1)
            }
            atoms = np.sort(self.obj.atoms.indices)
        else:
            index_attribute = "id"
            mapping = {id_: id_ for id_ in self.obj.atoms.ids}
            atoms = np.sort(self.obj.atoms.ids)
        if self.bonds == "conect":
            bonds = (
                (
                    getattr(bond[0], index_attribute),
                    getattr(bond[1], index_attribute),
                )
                for bond in bondset
                if not bond.is_guessed
            )
        elif self.bonds == "all":
            bonds = (
                (
                    getattr(bond[0], index_attribute),
                    getattr(bond[1], index_attribute),
                )
                for bond in bondset
            )
        else:
            raise ValueError("bonds has to be either None, 'conect' or 'all'")

        con = collections.defaultdict(list)
        for a1, a2 in bonds:
            if not (a1 in mapping and a2 in mapping):
                continue
            if mapping[a1] >= 100000 or mapping[a2] >= 100000:
                warnings.warn(
                    "Atom with index >=100000 cannot write "
                    "bonds to PDB CONECT records."
                )
                return
            con[a2].append(a1)
            con[a1].append(a2)

        conect = (
            [mapping[a]] + sorted([mapping[at] for at in con[a]])
            for a in atoms
            if a in con
        )

        for c in conect:
            self.CONECT(c)

    def _update_frame(self, obj):
        """Method to initialize important attributes in writer from a AtomGroup or Universe *obj*.

        Attributes initialized/updated:

        * :attr:`PDBWriter.obj` (the entity that provides topology information *and*
          coordinates, either a :class:`~MDAnalysis.core.groups.AtomGroup` or a whole
          :class:`~MDAnalysis.core.universe.Universe`)
        * :attr:`PDBWriter.trajectory` (the underlying trajectory
          :class:`~MDAnalysis.coordinates.base.Reader`)
        * :attr:`PDBWriter.timestep` (the underlying trajectory
          :class:`~MDAnalysis.coordinates.timestep.Timestep`)

        Before calling :meth:`_write_next_frame` this method **must** be
        called at least once to enable extracting topology information from the
        current frame.
        """
        if isinstance(obj, Timestep):
            raise TypeError(
                "PDBWriter cannot write Timestep objects "
                "directly, since they lack topology information ("
                "atom names and types) required in PDB files"
            )
        if len(obj.atoms) == 0:
            raise IndexError("Cannot write empty AtomGroup")

        self.obj = obj
        self.ts = obj.universe.trajectory.ts

    def write(self, obj):
        """Write object *obj* at current trajectory frame to file.

        *obj* can be a selection (i.e. a
        :class:`~MDAnalysis.core.groups.AtomGroup`) or a whole
        :class:`~MDAnalysis.core.universe.Universe`.

        The last letter of the :attr:`~MDAnalysis.core.groups.Atom.segid` is
        used as the PDB chainID (but see :meth:`~PDBWriter.ATOM` for
        details).

        Parameters
        ----------
        obj
            The :class:`~MDAnalysis.core.groups.AtomGroup` or
            :class:`~MDAnalysis.core.universe.Universe` to write.
        """

        self._update_frame(obj)
        self._write_pdb_header()
        self._write_next_frame(self.ts, multiframe=self._multiframe)

    def write_all_timesteps(self, obj):
        pass

    def _write_next_frame(self, ts=None, **kwargs):
        """write a new timestep to the PDB file

        :Keywords:
          *ts*
             :class:`timestep.Timestep` object containing coordinates to be written to trajectory file;
             if ``None`` then :attr:`PDBWriter.ts`` is tried.
          *multiframe*
             ``False``: write a single frame (default); ``True`` behave as a trajectory writer

        .. Note::

           Before using this method with another :class:`timestep.Timestep` in the *ts*
           argument, :meth:`PDBWriter._update_frame` *must* be called
           with the :class:`~MDAnalysis.core.groups.AtomGroup.Universe` as
           its argument so that topology information can be gathered.


        .. versionchanged:: 1.0.0
           Renamed from `write_next_timestep` to `_write_next_frame`.
        """
        if ts is None:
            try:
                ts = self.ts
            except AttributeError:
                errmsg = (
                    "PBDWriter: no coordinate data to write to "
                    "trajectory file"
                )
                raise NoDataError(errmsg) from None
        self._check_pdb_coordinates()
        self._write_timestep(ts, **kwargs)

    @functools.cache
    def _deduce_PDB_atom_name(self, atomname, resname):
        """Deduce how the atom name should be aligned.

        Atom name format can be deduced from the atom type, yet atom type is
        not always available. This function uses the atom name and residue name
        to deduce how the atom name should be formatted. The rules in use got
        inferred from an analysis of the PDB. See gist at
        <https://gist.github.com/jbarnoud/37a524330f29b5b7b096> for more
        details.
        """
        if atomname == "":
            return ""
        if len(atomname) >= 4:
            return atomname[:4]
        elif len(atomname) == 1:
            return " {}  ".format(atomname)
        elif (
            resname == atomname
            or atomname[:2] in self.ions
            or atomname == "UNK"
            or (resname in self.special_hg and atomname[:2] == "HG")
            or (resname in self.special_cl and atomname[:2] == "CL")
            or Pair(resname, atomname) in self.include_pairs
        ) and Pair(resname, atomname) not in self.exclude_pairs:
            return "{:<4}".format(atomname)
        return " {:<3}".format(atomname)

    @staticmethod
    def _format_PDB_charges(charges: np.ndarray) -> np.ndarray:
        """Format formal charges to match PDB requirements.

        Formal charge entry is set to empty if charge is 0, otherwise the
        charge is set to a two character ```<charge value><charge sign>``
        entry, e.g. ``1+`` or ``2-``.

        This method also verifies that formal charges can adhere to the PDB
        format (i.e. charge cannot be > 9 or < -9).

        Parameters
        ----------
        charges: np.ndarray
            NumPy array of integers representing the formal charges of
            the atoms being written.

        Returns
        -------
        np.ndarray
            NumPy array of dtype object with strings representing the
            formal charges of the atoms being written.
        """
        if not np.issubdtype(charges.dtype, np.integer):
            raise ValueError("formal charges array should be of `int` type")

        outcharges = charges.astype(object)
        outcharges[outcharges == 0] = ""  # empty strings for no charge case
        for i in np.where(charges < 0)[0]:
            if charges[i] < -9:
                errmsg = "formal charge < -9 is not supported by PDB standard"
                raise ValueError(errmsg)
            outcharges[i] = f"{abs(charges[i])}-"
        for i in np.where(charges > 0)[0]:
            if charges[i] > 9:
                errmsg = "formal charge > 9 is not supported by PDB standard"
                raise ValueError(errmsg)
            outcharges[i] = f"{charges[i]}+"
        return outcharges

    def _write_timestep(self, ts, multiframe=False):
        """Write a new timestep *ts* to file

        Does unit conversion if necessary.

        By setting *multiframe* = ``True``, MODEL_ ... ENDMDL_ records are
        written to represent trajectory frames in a multi-model PDB file. (At
        the moment we do *not* write the NUMMDL_ record.)

        The *multiframe* = ``False`` keyword signals that the
        :class:`PDBWriter` is in single frame mode and no MODEL_
        records are written.

        .. versionchanged:: 0.7.6
           The *multiframe* keyword was added, which completely determines if
           MODEL_ records are written. (Previously, this was decided based on
           the underlying trajectory and only if ``len(traj) > 1`` would
           MODEL records have been written.)

        .. versionchanged:: 1.0.0
           ChainID now comes from the last character of segid, as stated in
           the documentation. An indexing issue meant it previously used the
           first charater (Issue #2224)

        .. versionchanged:: 2.0.0
           When only :attr:`record_types` attribute is present, instead of
           using ATOM_ for both ATOM_ and HETATM_, HETATM_ record
           types are properly written out (Issue #1753).
           Writing now only uses the contents of the elements attribute
           instead of guessing by default. If the elements are missing,
           empty records are written out (Issue #2423).
           Atoms are now checked for a valid chainID instead of being
           overwritten by the last letter of the `segid` (Issue #3144).

        """
        atoms = self.obj.atoms
        pos = atoms.positions
        if self.convert_units:
            pos = self.convert_pos_to_native(pos, inplace=False)

        if multiframe:
            self.MODEL(self.frames_written + 1)

        def get_attr(attrname, default):
            """Try and pull info off atoms, else fake it

            attrname - the field to pull of AtomGroup (plural!)
            default - default value in case attrname not found
            """
            try:
                return getattr(atoms, attrname)
            except AttributeError:
                if self.frames_written == 0:
                    warnings.warn(
                        "Found no information for attr: '{}'"
                        " Using default value of '{}'"
                        "".format(attrname, default)
                    )
                return np.array([default] * len(atoms))

        altlocs = get_attr("altLocs", " ")
        resnames = get_attr("resnames", "UNK")
        icodes = get_attr("icodes", " ")
        segids = get_attr("segids", " ")
        chainids = get_attr("chainIDs", "")
        resids = get_attr("resids", 1)
        occupancies = get_attr("occupancies", 1.0)
        tempfactors = get_attr("tempfactors", 0.0)
        atomnames = get_attr("names", "X")
        elements = get_attr("elements", " ")
        record_types = get_attr("record_types", "ATOM")
        formal_charges = self._format_PDB_charges(get_attr("formalcharges", 0))

        def validate_chainids(chainids, default):
            """Validate each atom's chainID

            chainids - np array of chainIDs
            default - default value in case chainID is considered invalid
            """
            invalid_length_ids = False
            invalid_char_ids = False
            missing_ids = False

            for i, chainid in enumerate(chainids):
                if chainid == "":
                    missing_ids = True
                    chainids[i] = default
                elif len(chainid) > 1:
                    invalid_length_ids = True
                    chainids[i] = default
                elif not chainid.isalnum():
                    invalid_char_ids = True
                    chainids[i] = default

            if invalid_length_ids:
                warnings.warn(
                    "Found chainIDs with invalid length."
                    " Corresponding atoms will use value of '{}'"
                    "".format(default)
                )
            if invalid_char_ids:
                warnings.warn(
                    "Found chainIDs using unnaccepted character."
                    " Corresponding atoms will use value of '{}'"
                    "".format(default)
                )
            if missing_ids:
                warnings.warn(
                    "Found missing chainIDs."
                    " Corresponding atoms will use value of '{}'"
                    "".format(default)
                )
            return chainids

        chainids = validate_chainids(chainids, "X")

        if not self._reindex:
            try:
                atom_ids = atoms.ids
            except AttributeError:
                raise NoDataError(
                    'The "id" topology attribute is not set. '
                    "Either set the attribute or use reindex=True."
                )
        else:
            atom_ids = np.arange(len(atoms)) + 1

        for i in range(len(atoms)):
            vals = {}
            vals["serial"] = util.ltruncate_int(
                atom_ids[i], 5
            )  # check for overflow here?
            vals["name"] = self._deduce_PDB_atom_name(
                atomnames[i], resnames[i]
            )
            vals["altLoc"] = altlocs[i][:1]
            vals["resName"] = resnames[i][:4]
            vals["resSeq"] = util.ltruncate_int(resids[i], 4)
            vals["iCode"] = icodes[i][:1]
            vals["pos"] = pos[i]  # don't take off atom so conversion works
            vals["occupancy"] = occupancies[i]
            vals["tempFactor"] = tempfactors[i]
            vals["segID"] = segids[i][:4]
            vals["chainID"] = chainids[i]
            vals["element"] = elements[i][:2].upper()
            vals["charge"] = formal_charges[i]

            try:
                self.pdbfile.write(self.fmt[record_types[i]].format(**vals))
            except KeyError:
                errmsg = (
                    f"Found {record_types[i]} for the record type, but "
                    f"only allowed types are ATOM or HETATM"
                )
                raise ValueError(errmsg) from None

        if multiframe:
            self.ENDMDL()
        self.frames_written += 1

    def HEADER(self, trajectory):
        """Write HEADER_ record.

        .. versionchanged:: 0.20.0
            Strip `trajectory.header` since it can be modified by the user and should be
            sanitized (Issue #2324)
        """
        if not hasattr(trajectory, "header"):
            return
        header = trajectory.header.strip()
        self.pdbfile.write(self.fmt["HEADER"].format(header))

    def TITLE(self, *title):
        """Write TITLE_ record."""
        line = " ".join(title)  # TODO: should do continuation automatically
        self.pdbfile.write(self.fmt["TITLE"].format(line))

    def REMARK(self, *remarks):
        """Write generic REMARKS_ record (without number).

        Each string provided in *remarks* is written as a separate REMARKS_
        record.

        """
        for remark in remarks:
            self.pdbfile.write(self.fmt["REMARK"].format(remark))

    def COMPND(self, trajectory):
        if not hasattr(trajectory, "compound"):
            return
        compound = trajectory.compound
        for c in compound:
            self.pdbfile.write(self.fmt["COMPND"].format(c))

    def CRYST1(self, dimensions, spacegroup="P 1", zvalue=1):
        """Write CRYST1_ record."""
        self.pdbfile.write(
            self.fmt["CRYST1"].format(
                box=dimensions[:3],
                ang=dimensions[3:],
                spacegroup=spacegroup,
                zvalue=zvalue,
            )
        )

    def MODEL(self, modelnumber):
        """Write the MODEL_ record.

        .. note::

           The maximum MODEL number is limited to 9999 in the PDB
           standard (i.e., 4 digits). If frame numbers are larger than
           9999, they will wrap around, i.e., 9998, 9999, 0, 1, 2, ...

        .. versionchanged:: 0.19.0
           Maximum model number is enforced.

        """
        self.pdbfile.write(
            self.fmt["MODEL"].format(int(str(modelnumber)[-4:]))
        )

    def END(self):
        """Write END_ record.

        Only a single END record is written. Calling END multiple times has no
        effect. Because :meth:`~PDBWriter.close` also calls this
        method right before closing the file it is recommended to *not* call
        :meth:`~PDBWriter.END` explicitly.

        """
        if not self.has_END:
            self.pdbfile.write(self.fmt["END"])
        self.has_END = True

    def ENDMDL(self):
        """Write the ENDMDL_ record."""
        self.pdbfile.write(self.fmt["ENDMDL"])

    def CONECT(self, conect):
        """Write CONECT_ record."""
        conect = ["{0:5d}".format(entry) for entry in conect]
        conect = "".join(conect)
        self.pdbfile.write(self.fmt["CONECT"].format(conect))


class ExtendedPDBReader(PDBReader):

    format = "XPDB"


class MultiPDBWriter(PDBWriter):

    format = ["PDB", "ENT"]
    multiframe = True  # For Writer registration
    singleframe = False
