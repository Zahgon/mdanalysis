

import copy
import warnings
from contextlib import suppress
from functools import lru_cache
from io import StringIO

import numpy as np

from ..coordinates import memory
from ..coordinates.PDB import PDBWriter
from ..core.topologyattrs import _TOPOLOGY_ATTRS
from ..exceptions import NoDataError
from . import base
from .RDKitInferring import RDBONDORDER, MDAnalysisInferrer

with suppress(ImportError):
    from rdkit import Chem

RDATTRIBUTES = {
    "altLocs": "AltLoc",
    "chainIDs": "ChainId",
    "icodes": "InsertionCode",
    "names": "Name",
    "occupancies": "Occupancy",
    "resnames": "ResidueName",
    "resids": "ResidueNumber",
    "segindices": "SegmentNumber",
    "tempfactors": "TempFactor",
}
DEFAULT_INFERER = MDAnalysisInferrer()
_infer_bo_and_charges = DEFAULT_INFERER._infer_bo_and_charges
_standardize_patterns = DEFAULT_INFERER._standardize_patterns
MONATOMIC_CATION_CHARGES = MDAnalysisInferrer.MONATOMIC_CATION_CHARGES
STANDARDIZATION_REACTIONS = MDAnalysisInferrer.STANDARDIZATION_REACTIONS

_deduce_PDB_atom_name = PDBWriter(StringIO())._deduce_PDB_atom_name


class RDKitReader(memory.MemoryReader):

    format = "RDKIT"

    units = {"time": None, "length": "Angstrom"}

    @staticmethod
    def _format_hint(thing):
        pass

    def __init__(self, filename, **kwargs):
        """Read coordinates from an RDKit molecule.
        Each conformer in the original RDKit molecule will be read as a frame
        in the resulting universe.

        Parameters
        ----------
        filename : rdkit.Chem.rdchem.Mol
            RDKit molecule
        """
        n_atoms = filename.GetNumAtoms()
        coordinates = np.array(
            [conf.GetPositions() for conf in filename.GetConformers()],
            dtype=np.float32,
        )
        if coordinates.size == 0:
            warnings.warn("No coordinates found in the RDKit molecule")
            coordinates = np.empty((1, n_atoms, 3), dtype=np.float32)
            coordinates[:] = np.nan
        super(RDKitReader, self).__init__(coordinates, order="fac", **kwargs)


class RDKitConverter(base.ConverterBase):

    lib = "RDKIT"
    units = {"time": None, "length": "Angstrom"}

    def convert(
        self,
        obj,
        cache=True,
        implicit_hydrogens=False,
        force=False,
        inferrer=DEFAULT_INFERER,
        **kwargs,
    ):
        """Write selection at current trajectory frame to
        :class:`~rdkit.Chem.rdchem.Mol`.

        Parameters
        -----------
        obj : :class:`~MDAnalysis.core.groups.AtomGroup` or
            :class:`~MDAnalysis.core.universe.Universe`
        cache : bool
            Use a cached copy of the molecule's topology when available. To be
            used, the cached molecule and the new one have to be made from the
            same AtomGroup selection and with the same arguments passed
            to the converter
        inferrer : Optional[Callable[[Chem.Mol], Chem.Mol]]
            A callable to infer bond orders and charges for the RDKit molecule
            created by the converter. If ``None``, inferring is skipped.
        implicit_hydrogens : bool
           Whether to allow implicit hydrogens on the molecule or not.
        force : bool
            Force the conversion when no hydrogens were detected but
            ``inferrer`` is not ``None``. Useful for inorganic molecules
            mostly.
        NoImplicit : bool
            Opposite of ``implicit_hydrogens``.

            .. deprecated:: 2.10.0
                Use ``implicit_hydrogens`` instead (with an opposite value).
        max_iter : int
            Maximum number of iterations to standardize conjugated systems.
            See :meth:`~MDAnalysis.converters.RDKitInferring.MDAnalysisInferrer._rebuild_conjugated_bonds`.

            .. deprecated:: 2.10.0
                Use ``inferrer=MDAnalysisInferrer(max_iter=...)`` instead.
        """

        try:
            from rdkit import Chem
        except ImportError:
            raise ImportError(
                "RDKit is required for the RDKitConverter but "
                "it's not installed. Try installing it with \n"
                "`conda install -c conda-forge rdkit` or `pip install rdkit`"
            ) from None
        try:
            ag = obj.atoms
        except AttributeError:
            raise TypeError(
                f"No `atoms` attribute in object of type {type(obj)!r}, "
                "please use a valid AtomGroup or Universe"
            ) from None

        if (max_iter := kwargs.get("max_iter")) is not None:
            warnings.warn(
                "Using `max_iter` is deprecated, use "
                "`inferrer=MDAnalysisInferrer(max_iter=...)` instead",
                DeprecationWarning,
            )
            if isinstance(inferrer, MDAnalysisInferrer):
                inferrer = MDAnalysisInferrer(max_iter=max_iter)

        if (NoImplicit := kwargs.get("NoImplicit")) is not None:
            warnings.warn(
                "Using `NoImplicit` is deprecated, use `implicit_hydrogens` "
                " instead. To disable bond order and formal charge inferring, "
                "use `inferrer=None`",
                DeprecationWarning,
            )
            implicit_hydrogens = not NoImplicit
            if implicit_hydrogens:
                inferrer = None

        params = dict(
            implicit_hydrogens=implicit_hydrogens,
            force=force,
            inferrer=inferrer,
        )
        if cache:
            mol = atomgroup_to_mol(ag, **params)
            mol = copy.deepcopy(mol)
        else:
            mol = atomgroup_to_mol.__wrapped__(ag, **params)

        if hasattr(ag, "positions"):
            if np.isnan(ag.positions).any() or np.allclose(
                ag.positions, 0.0, rtol=0.0, atol=1e-12
            ):
                warnings.warn(
                    "NaN or empty coordinates detected in coordinates, "
                    "the output molecule will not have 3D coordinates "
                    "assigned"
                )
            else:
                conf = Chem.Conformer(mol.GetNumAtoms())
                for atom in mol.GetAtoms():
                    idx = atom.GetIdx()
                    xyz = ag.positions[idx].astype(float)
                    conf.SetAtomPosition(idx, xyz)
                mol.AddConformer(conf)
                Chem.AssignStereochemistryFrom3D(mol)
                Chem.SetDoubleBondNeighborDirections(mol)

        return mol


@lru_cache(maxsize=2)
def atomgroup_to_mol(
    ag,
    implicit_hydrogens=False,
    force=False,
    inferrer=DEFAULT_INFERER,
    **kwargs,
):
    """Converts an AtomGroup to an RDKit molecule without coordinates.

    Parameters
    -----------
    ag : MDAnalysis.core.groups.AtomGroup
        The AtomGroup to convert
    implicit_hydrogens : bool
        Whether to allow implicit hydrogens on the molecule or not.
    force : bool
        Force the conversion when no hydrogens were detected but ``inferrer``
        is not ``None``. Useful for inorganic molecules mostly.
    inferrer : Optional[Callable[[rdkit.Chem.rdchem.Mol], rdkit.Chem.rdchem.Mol]]
        A callable to infer bond orders and charges for the RDKit molecule
        created by the converter. If ``None``, inferring is skipped.
    NoImplicit : bool
        Opposite of ``implicit_hydrogens``.

        .. deprecated:: 2.10.0
            Use ``implicit_hydrogens`` instead (with an opposite value).
    max_iter : int
        Maximum number of iterations to standardize conjugated systems.
        See :meth:`~MDAnalysis.converters.RDKitInferring.MDAnalysisInferrer._rebuild_conjugated_bonds`.

        .. deprecated:: 2.10.0
            Use ``inferrer=MDAnalysisInferrer(max_iter=...)`` instead.


    .. versionchanged:: 2.10.0
        Added ``inferrer`` to specify a callable that can transform the
        molecule (this operation is cached).

    .. deprecated:: 2.10.0
        Deprecated ``NoImplicit`` in favor of ``implicit_hydrogens``.
        Deprecated ``max_iter``, replaced by
        ``inferrer=MDAnalysisInferrer(max_iter=...)``.
    """
    try:
        elements = ag.elements
    except NoDataError:
        raise AttributeError(
            "The `elements` attribute is required for the RDKitConverter "
            "but is not present in this AtomGroup. Please refer to the "
            "documentation to guess elements from other attributes or "
            "type `help(MDAnalysis.topology.guessers)`"
        ) from None

    if "H" not in ag.elements:
        if force:
            warnings.warn(
                "No hydrogen atom found in the topology. "
                "Forcing to continue the conversion."
            )
        elif inferrer is not None:
            raise AttributeError(
                "No hydrogen atom could be found in the topology, but the "
                "converter requires all hydrogens to be explicit. You can use "
                "the parameter ``inferrer=None`` when using the converter "
                "to disable inferring bond orders and charges. You can also "
                "use ``force=True`` to ignore this error."
            )

    if (NoImplicit := kwargs.pop("NoImplicit", None)) is not None:
        warnings.warn(
            "Using `NoImplicit` is deprecated, use `implicit_hydrogens` "
            "instead. To disable bond order and formal charge inferring, use "
            "`inferrer=None`",
            DeprecationWarning,
        )
        implicit_hydrogens = not NoImplicit
        if implicit_hydrogens:
            inferrer = None
    if kwargs:
        raise ValueError(f"Found unexpected arguments: {kwargs}.")

    pdb_attrs = {}
    for attr in RDATTRIBUTES:
        if hasattr(ag, attr):
            pdb_attrs[attr] = getattr(ag, attr)
    resnames = pdb_attrs.get("resnames", None)
    if resnames is None:

        def get_resname(idx):
            return ""

    else:

        def get_resname(idx):
            return resnames[idx]

    other_attrs = {}
    for attr in ["charges", "segids", "types", "names"]:
        if hasattr(ag, attr):
            other_attrs[attr] = getattr(ag, attr)

    mol = Chem.RWMol()
    NoImplicit = not implicit_hydrogens
    atom_mapper = {}

    for i, (atom, element) in enumerate(zip(ag, elements)):
        rdatom = Chem.Atom(element.capitalize())
        rdatom.SetNoImplicit(NoImplicit)
        mi = Chem.AtomPDBResidueInfo()
        for attr, values in pdb_attrs.items():
            _add_mda_attr_to_rdkit(attr, values[i], mi, get_resname(i))
        rdatom.SetMonomerInfo(mi)
        for attr, values in other_attrs.items():
            attr = f"_MDAnalysis_{_TOPOLOGY_ATTRS[attr].singular}"
            _set_atom_property(rdatom, attr, values[i])
        _set_atom_property(rdatom, "_MDAnalysis_index", i)
        index = mol.AddAtom(rdatom)
        atom_mapper[atom.ix] = index

    try:
        ag.bonds
    except NoDataError:
        warnings.warn(
            "No `bonds` attribute in this AtomGroup. Guessing bonds based "
            "on atoms coordinates"
        )
        ag.guess_bonds()

    for bond in ag.bonds:
        try:
            bond_indices = [atom_mapper[i] for i in bond.indices]
        except KeyError:
            continue
        bond_type = RDBONDORDER.get(bond.order, Chem.BondType.SINGLE)
        mol.AddBond(*bond_indices, bond_type)

    mol.UpdatePropertyCache(strict=False)

    if inferrer is not None:
        mol = inferrer(mol)

    return mol


def set_converter_cache_size(maxsize):
    pass


def _add_mda_attr_to_rdkit(attr, value, mi, resname=""):
    """Converts an MDAnalysis atom attribute into the RDKit equivalent and
    stores it into an RDKit :class:`~rdkit.Chem.rdchem.AtomPDBResidueInfo`.

    Parameters
    ----------
    attr : str
        Name of the atom attribute in MDAnalysis in the singular form
    value : object, np.int or np.float
        Attribute value as found in the AtomGroup
    mi : rdkit.Chem.rdchem.AtomPDBResidueInfo
        MonomerInfo object that will store the relevant atom attributes
    resname : str
        Residue name of the atom, if available
    """
    if isinstance(value, np.generic):
        value = value.item()
    if attr == "names":
        value = _deduce_PDB_atom_name(value, resname)

    rdattr = RDATTRIBUTES[attr]
    getattr(mi, f"Set{rdattr}")(value)












def _ignore_prop(atom, attr, value):
    pass


_atom_property_dispatcher = {
    str: _set_str_prop,
    float: _set_float_prop,
    np.float32: _set_np_float_prop,
    np.float64: _set_np_float_prop,
    int: _set_int_prop,
    np.int8: _set_np_int_prop,
    np.int16: _set_np_int_prop,
    np.int32: _set_np_int_prop,
    np.int64: _set_np_int_prop,
    np.uint8: _set_np_int_prop,
    np.uint16: _set_np_int_prop,
    np.uint32: _set_np_int_prop,
    np.uint64: _set_np_int_prop,
}


def _set_atom_property(atom, attr, value):
    """Saves any attribute and value into an RDKit atom property"""
    _atom_property_dispatcher.get(type(value), _ignore_prop)(atom, attr, value)
