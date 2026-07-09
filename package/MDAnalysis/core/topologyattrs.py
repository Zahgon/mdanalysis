

from collections import defaultdict
import copy
import functools
import itertools
import numbers
from inspect import signature as inspect_signature
import warnings
import textwrap
from types import MethodType

try:
    import Bio.Seq
    import Bio.SeqRecord
except ImportError:
    HAS_BIOPYTHON = False
else:
    HAS_BIOPYTHON = True

import numpy as np

from ..lib.util import (
    cached,
    convert_aa_code,
    iterable,
    warn_if_not_unique,
    unique_int_1d,
    check_atomgroup_not_empty,
)
from ..lib import transformations, mdamath
from ..exceptions import NoDataError, SelectionError
from .topologyobjects import TopologyGroup
from . import selection
from .groups import (
    ComponentBase,
    GroupBase,
    Atom,
    Residue,
    Segment,
    AtomGroup,
    ResidueGroup,
    SegmentGroup,
    check_wrap_and_unwrap,
    _pbc_to_wrap,
)
from .. import _TOPOLOGY_ATTRS, _TOPOLOGY_TRANSPLANTS, _TOPOLOGY_ATTRNAMES


def _check_length(func):
    pass


def _wronglevel_error(attr, group):
    """Generate an error for setting attr at wrong level

    attr : TopologyAttr that was accessed
    group : Offending Component/Group

    Eg:
    setting mass of residue, gets called with attr=Masses, group=residue

    raises a NotImplementedError with:
    'Cannot set masses from Residue.  Use 'Residue.atoms.masses'

    Mainly used to ensure consistent and helpful error messages
    """
    if isinstance(group, (Atom, AtomGroup)):
        group_level = 1
    elif isinstance(group, (Residue, ResidueGroup)):
        group_level = 2
    elif isinstance(group, (Segment, SegmentGroup)):
        group_level = 3

    if isinstance(attr, AtomAttr):
        corr_classes = ("atoms", "atom")
        attr_level = 1
    elif isinstance(attr, ResidueAttr):
        corr_classes = ("residues", "residue")
        attr_level = 2
    elif isinstance(attr, SegmentAttr):
        corr_classes = ("segments", "segment")
        attr_level = 3

    if isinstance(group, ComponentBase) and (attr_level > group_level):
        correct = corr_classes[1]
        attrname = attr.singular
    else:
        correct = corr_classes[0]
        attrname = attr.attrname

    err_msg = "Cannot set {attr} from {cls}. Use '{cls}.{correct}.{attr} = '"

    return NotImplementedError(
        err_msg.format(
            attr=attrname,
            cls=group.__class__.__name__,
            correct=correct,
        )
    )


def _build_stub(method_name, method, attribute_name):
    """
    Build a stub for a transplanted method.

    A transplanted stub is a dummy method that gets attached to a core class
    (usually from :mod:`MDAnalysis.core.groups`) and raises a
    :exc:`NoDataError`.
    The stub mimics the original method for everything that has traits with the
    documentation (docstring, name, signature). It gets overwritten by the
    actual method when the latter is transplanted at universe creation.

    Parameters
    ----------
    method_name: str
        The name of the attribute in the destination class.
    method: Callable
        The method to be mimicked.
    attribute_name: str
        The name topology attribute that is required for the method to be
        relevant (e.g. masses, charges, ...)

    Returns
    -------
    The stub.
    """


    annotation = textwrap.dedent(
        """\
        .. note::

          This requires the underlying topology to have {}. Otherwise, a
          :exc:`~MDAnalysis.exceptions.NoDataError` is raised.


    """.format(
            attribute_name
        )
    )
    stub_method.__doc__ = textwrap.dedent(method.__doc__) + "\n\n" + annotation
    stub_method.__name__ = method_name
    stub_method.__signature__ = inspect_signature(method)
    return stub_method


def _attach_transplant_stubs(attribute_name, topology_attribute_class):
    """
    Transplant a stub for every method that will be transplanted from a
    topology attribute.

    Parameters
    ----------
    attribute_name: str
        User-facing name of the topology attribute (e.g. masses, charges, ...)
    topology_attribute_class:
        Topology attribute class to inspect for transplant methods.

    """
    transplants = topology_attribute_class.transplants
    for dest_class, methods in transplants.items():
        if dest_class == "Universe":
            from .universe import Universe

            dest_class = Universe
        for method_name, method_callback in methods:
            if method_name.startswith("_"):
                continue

            is_property = False
            try:
                method_callback = method_callback.fget
                is_property = True
            except AttributeError:
                pass
            stub = _build_stub(method_name, method_callback, attribute_name)
            if is_property:
                setattr(dest_class, method_name, property(stub, None, None))
            else:
                setattr(dest_class, method_name, stub)


BFACTOR_WARNING = (
    "The bfactor topology attribute is only "
    "provided as an alias to the tempfactor "
    "attribute. It will be removed in "
    "3.0. Please use the tempfactor attribute "
    "instead."
)


def deprecate_bfactor_warning(func):
    def wrapper(*args, **kwargs):
        pass

    return wrapper


class _TopologyAttrMeta(type):

    def __init__(cls, name, bases, classdict):
        type.__init__(type, name, bases, classdict)
        attrname = classdict.get("attrname")
        singular = classdict.get("singular", attrname)

        if attrname is None:
            attrname = singular

        if singular:
            _TOPOLOGY_ATTRS[singular] = _TOPOLOGY_ATTRS[attrname] = cls
            _singular = singular.lower().replace("_", "")
            _attrname = attrname.lower().replace("_", "")
            _TOPOLOGY_ATTRNAMES[_singular] = singular
            _TOPOLOGY_ATTRNAMES[_attrname] = attrname

            for clstype, transplants in cls.transplants.items():
                for name, method in transplants:
                    _TOPOLOGY_TRANSPLANTS[name] = [attrname, method, clstype]
                    clean = name.lower().replace("_", "")
                    _TOPOLOGY_ATTRNAMES[clean] = name

        for attr in ["singular", "attrname"]:
            try:
                attrname = classdict[attr]
            except KeyError:
                pass
            else:
                _attach_transplant_stubs(attrname, cls)

        if singular not in selection.SameSelection.prop_trans:
            selection.SameSelection.prop_trans[singular] = attrname

        if singular not in selection.PropertySelection.props:
            selection.PropertySelection.props[singular] = attrname

        if singular not in selection._SELECTIONDICT:
            dtype = classdict.get("dtype")
            if dtype is not None:
                per_obj = classdict.get("per_object", bases[0].per_object)
                try:
                    selection.gen_selection_class(
                        singular, attrname, dtype, per_obj
                    )
                except ValueError:
                    msg = (
                        "A selection keyword could not be "
                        "automatically generated for the "
                        f"{singular} attribute. If you need a "
                        "selection keyword, define it manually "
                        "by subclassing core.selection.Selection"
                    )
                    warnings.warn(msg)

        if attrname == "tempfactors":
            _TOPOLOGY_ATTRS["bfactor"] = _TOPOLOGY_ATTRS["bfactors"] = cls
            selcls = selection.gen_selection_class(
                "bfactor",
                "bfactors",
                classdict.get("dtype"),
                per_object="atom",
            )
            selcls.apply = deprecate_bfactor_warning(selcls.apply)


class TopologyAttr(object, metaclass=_TopologyAttrMeta):

    attrname = "topologyattrs"
    singular = "topologyattr"
    per_object = None  # ie Resids per_object = 'residue'
    top = None  # pointer to Topology object
    transplants = defaultdict(list)
    target_classes = []

    groupdoc = None
    singledoc = None
    dtype = None

    def __init__(self, values, guessed=False):
        if self.dtype is None:
            self.values = values
        else:
            self.values = np.asarray(values, dtype=self.dtype)
        self._guessed = guessed

    @staticmethod
    def _gen_initial_values(n_atoms, n_residues, n_segments):
        """Populate an initial empty data structure for this Attribute

        The only provided parameters are the "shape" of the Universe

        Eg for charges, provide np.zeros(n_atoms)
        """
        raise NotImplementedError("No default values")

    @classmethod
    def from_blank(
        cls, n_atoms=None, n_residues=None, n_segments=None, values=None
    ):
        """Create a blank version of this TopologyAttribute

        Parameters
        ----------
        n_atoms : int, optional
          Size of the TopologyAttribute atoms
        n_residues: int, optional
          Size of the TopologyAttribute residues
        n_segments : int, optional
          Size of the TopologyAttribute segments
        values : optional
          Initial values for the TopologyAttribute
        """
        if values is None:
            values = cls._gen_initial_values(n_atoms, n_residues, n_segments)
        elif cls.dtype is not None:
            values = np.asarray(values, dtype=cls.dtype)
        return cls(values)

    def copy(self):
        """Return a deepcopy of this attribute"""
        return self.__class__(self.values.copy(), guessed=self._guessed)

    def __len__(self):
        """Length of the TopologyAttr at its intrinsic level."""
        return len(self.values)

    def __getitem__(self, group):
        """Accepts an AtomGroup, ResidueGroup or SegmentGroup"""
        if isinstance(group, (Atom, AtomGroup)):
            return self.get_atoms(group)
        elif isinstance(group, (Residue, ResidueGroup)):
            return self.get_residues(group)
        elif isinstance(group, (Segment, SegmentGroup)):
            return self.get_segments(group)

    def __setitem__(self, group, values):
        if isinstance(group, (Atom, AtomGroup)):
            return self.set_atoms(group, values)
        elif isinstance(group, (Residue, ResidueGroup)):
            return self.set_residues(group, values)
        elif isinstance(group, (Segment, SegmentGroup)):
            return self.set_segments(group, values)

    @property
    def is_guessed(self):
        pass

    def _add_new(self, newval):
        pass

    def get_atoms(self, ag):
        """Get atom attributes for a given AtomGroup"""
        raise NoDataError

    def set_atoms(self, ag, values):
        """Set atom attributes for a given AtomGroup"""
        raise NotImplementedError

    def get_residues(self, rg):
        """Get residue attributes for a given ResidueGroup"""
        raise NoDataError

    def set_residues(self, rg, values):
        """Set residue attributes for a given ResidueGroup"""
        raise NotImplementedError

    def get_segments(self, sg):
        """Get segment attributes for a given SegmentGroup"""
        raise NoDataError

    def set_segments(self, sg, values):
        """Set segmentattributes for a given SegmentGroup"""
        raise NotImplementedError

    @classmethod
    def are_values_missing(cls, values):
        """check if an attribute has a missing value

        .. versionadded:: 2.8.0
        """
        missing_value_label = getattr(cls, "missing_value_label", None)

        if missing_value_label is np.nan:
            return np.isnan(values)
        else:
            return values == missing_value_label




class Atomindices(TopologyAttr):

    attrname = "indices"
    singular = "index"
    target_classes = [AtomGroup, ResidueGroup, SegmentGroup, Atom]
    dtype = int

    def __init__(self):
        self._guessed = False

    def set_atoms(self, ag, values):
        raise AttributeError("Atom indices are fixed; they cannot be reset")

    def get_atoms(self, ag):
        return ag.ix

    def get_residues(self, rg):
        return list(self.top.tt.residues2atoms_2d(rg.ix))

    def get_segments(self, sg):
        return list(self.top.tt.segments2atoms_2d(sg.ix))


class Resindices(TopologyAttr):

    attrname = "resindices"
    singular = "resindex"
    target_classes = [AtomGroup, ResidueGroup, SegmentGroup, Atom, Residue]
    dtype = int

    def __init__(self):
        self._guessed = False

    def get_atoms(self, ag):
        return self.top.tt.atoms2residues(ag.ix)

    def get_residues(self, rg):
        return rg.ix

    def set_residues(self, rg, values):
        raise AttributeError("Residue indices are fixed; they cannot be reset")

    def get_segments(self, sg):
        return list(self.top.tt.segments2residues_2d(sg.ix))


class Segindices(TopologyAttr):

    attrname = "segindices"
    singular = "segindex"
    dtype = int
    target_classes = [
        AtomGroup,
        ResidueGroup,
        SegmentGroup,
        Atom,
        Residue,
        Segment,
    ]

    def __init__(self):
        self._guessed = False

    def get_atoms(self, ag):
        return self.top.tt.atoms2segments(ag.ix)

    def get_residues(self, rg):
        return self.top.tt.residues2segments(rg.ix)

    def get_segments(self, sg):
        return sg.ix

    def set_segments(self, sg, values):
        raise AttributeError("Segment indices are fixed; they cannot be reset")




class AtomAttr(TopologyAttr):

    attrname = "atomattrs"
    singular = "atomattr"
    target_classes = [AtomGroup, ResidueGroup, SegmentGroup, Atom]

    def get_atoms(self, ag):
        return self.values[ag.ix]

    @_check_length
    def set_atoms(self, ag, values):
        self.values[ag.ix] = values

    def get_residues(self, rg):
        """By default, the values for each atom present in the set of residues
        are returned in a single array. This behavior can be overriden in child
        attributes.

        """
        aixs = self.top.tt.residues2atoms_2d(rg.ix)
        return [self.values[aix] for aix in aixs]

    def set_residues(self, rg, values):
        raise _wronglevel_error(self, rg)

    def get_segments(self, sg):
        """By default, the values for each atom present in the set of residues
        are returned in a single array. This behavior can be overriden in child
        attributes.

        """
        aixs = self.top.tt.segments2atoms_2d(sg.ix)
        return [self.values[aix] for aix in aixs]

    def set_segments(self, sg, values):
        raise _wronglevel_error(self, sg)


class Atomids(AtomAttr):

    attrname = "ids"
    singular = "id"
    per_object = "atom"
    dtype = int

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.arange(1, na + 1)


class _StringInternerMixin:

    def __init__(self, vals, guessed=False):
        self._guessed = guessed

        self.namedict = dict()  # maps str to nmidx
        name_lookup = []  # maps idx to str

        self.nmidx = np.zeros_like(vals, dtype=int)  # the lookup for each atom

        for i, val in enumerate(vals):
            try:
                self.nmidx[i] = self.namedict[val]
            except KeyError:
                nextidx = len(self.namedict)
                self.namedict[val] = nextidx
                name_lookup.append(val)

                self.nmidx[i] = nextidx

        self.name_lookup = np.array(name_lookup, dtype=object)
        self.values = self.name_lookup[self.nmidx]

    def _add_new(self, newval):
        pass

    def _set_X(self, ag, values):
        newnames = []

        if isinstance(values, str):
            try:
                newidx = self.namedict[values]
            except KeyError:
                newidx = len(self.namedict)
                self.namedict[values] = newidx
                newnames.append(values)
        else:
            newidx = np.zeros_like(values, dtype=int)
            for i, val in enumerate(values):
                try:
                    newidx[i] = self.namedict[val]
                except KeyError:
                    nextidx = len(self.namedict)
                    self.namedict[val] = nextidx
                    newnames.append(val)
                    newidx[i] = nextidx

        self.nmidx[ag.ix] = (
            newidx  # newidx either single value or same size array
        )
        if newnames:
            self.name_lookup = np.concatenate([self.name_lookup, newnames])
        self.values = self.name_lookup[self.nmidx]


class AtomStringAttr(_StringInternerMixin, AtomAttr):
    @_check_length
    def set_atoms(self, ag, values):
        return self._set_X(ag, values)

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.full(na, "", dtype=object)


class Atomnames(AtomStringAttr):

    attrname = "names"
    singular = "name"
    per_object = "atom"
    dtype = object
    transplants = defaultdict(list)

    def phi_selection(residue, c_name="C", n_name="N", ca_name="CA"):
        pass

    transplants[Residue].append(("phi_selection", phi_selection))

    def phi_selections(residues, c_name="C", n_name="N", ca_name="CA"):
        pass

    transplants[ResidueGroup].append(("phi_selections", phi_selections))

    def psi_selection(residue, c_name="C", n_name="N", ca_name="CA"):
        pass

    transplants[Residue].append(("psi_selection", psi_selection))

    def _get_next_residues_by_resid(residues):
        """Select list of Residues corresponding to the next resid for each
        residue in `residues`.

        Returns
        -------
        List of Residues
            List of the next residues in the Universe, by resid and segid.
            If not found, the corresponding item in the list is ``None``.

        .. versionadded:: 1.0.0
        """
        try:
            u = residues[0].universe
        except IndexError:
            return residues
        nxres = np.array([None] * len(residues), dtype=object)
        ix = np.arange(len(residues))
        last = max(residues.ix)
        if last == len(u.residues) - 1:
            notlast = residues.ix != last
            ix = ix[notlast]
            residues = residues[notlast]

        nxres[ix] = nxt = u.residues[residues.ix + 1]
        rsid = residues.segids
        nrid = residues.resids + 1
        sel = "segid {} and resid {}"

        wix = np.where((nxt.segids != rsid) | (nxt.resids != nrid))[0]
        if len(wix):
            for s, r, i in zip(rsid[wix], nrid[wix], wix):
                try:
                    nxres[ix[i]] = u.select_atoms(sel.format(s, r)).residues[0]
                except IndexError:
                    nxres[ix[i]] = None
        return nxres

    transplants[ResidueGroup].append(
        ("_get_next_residues_by_resid", _get_next_residues_by_resid)
    )

    def _get_prev_residues_by_resid(residues):
        """Select list of Residues corresponding to the previous resid for each
        residue in `residues`.

        Returns
        -------
        List of Residues
            List of the previous residues in the Universe, by resid and segid.
            If not found, the corresponding item in the list is ``None``.

        .. versionadded:: 1.0.0
        """
        try:
            u = residues[0].universe
        except IndexError:
            return residues
        pvres = np.array([None] * len(residues))
        pvres[:] = prev = u.residues[residues.ix - 1]
        rsid = residues.segids
        prid = residues.resids - 1
        sel = "segid {} and resid {}"

        wix = np.where((prev.segids != rsid) | (prev.resids != prid))[0]
        if len(wix):
            for s, r, i in zip(rsid[wix], prid[wix], wix):
                try:
                    pvres[i] = u.select_atoms(sel.format(s, r)).residues[0]
                except IndexError:
                    pvres[i] = None
        return pvres

    transplants[ResidueGroup].append(
        ("_get_prev_residues_by_resid", _get_prev_residues_by_resid)
    )

    def psi_selections(residues, c_name="C", n_name="N", ca_name="CA"):
        pass

    transplants[ResidueGroup].append(("psi_selections", psi_selections))

    def omega_selection(residue, c_name="C", n_name="N", ca_name="CA"):
        pass

    transplants[Residue].append(("omega_selection", omega_selection))

    def omega_selections(residues, c_name="C", n_name="N", ca_name="CA"):
        pass

    transplants[ResidueGroup].append(("omega_selections", omega_selections))

    def chi1_selection(
        residue,
        n_name="N",
        ca_name="CA",
        cb_name="CB",
        cg_name="CG CG1 OG OG1 SG",
    ):
        pass

    transplants[Residue].append(("chi1_selection", chi1_selection))

    def chi1_selections(
        residues,
        n_name="N",
        ca_name="CA",
        cb_name="CB",
        cg_name="CG CG1 OG OG1 SG",
    ):
        pass

    transplants[ResidueGroup].append(("chi1_selections", chi1_selections))


class Atomtypes(AtomStringAttr):

    attrname = "types"
    singular = "type"
    per_object = "atom"
    dtype = object


class Elements(AtomStringAttr):

    attrname = "elements"
    singular = "element"
    dtype = object

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.array(["" for _ in range(na)], dtype=object)


class Radii(AtomAttr):

    attrname = "radii"
    singular = "radius"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class RecordTypes(AtomStringAttr):

    attrname = "record_types"
    singular = "record_type"
    per_object = "atom"
    dtype = object

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.array(["ATOM"] * na, dtype=object)


class ChainIDs(AtomStringAttr):

    attrname = "chainIDs"
    singular = "chainID"
    per_object = "atom"
    dtype = object


class Tempfactors(AtomAttr):

    attrname = "tempfactors"
    singular = "tempfactor"
    per_object = "atom"
    dtype = float
    transplants = defaultdict(list)

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)

    @deprecate_bfactor_warning
    def bfactor(self):
        pass

    @deprecate_bfactor_warning
    def bfactor_setter(self, value):
        pass

    @deprecate_bfactor_warning
    def bfactors(self):
        pass

    @deprecate_bfactor_warning
    def bfactors_setter(self, value):
        pass

    transplants[Atom].append(
        ("bfactor", property(bfactor, bfactor_setter, None, bfactor.__doc__))
    )

    for group in (AtomGroup, Residue, ResidueGroup, Segment, SegmentGroup):
        transplants[group].append(
            (
                "bfactors",
                property(bfactors, bfactors_setter, None, bfactors.__doc__),
            )
        )


class Masses(AtomAttr):
    attrname = "masses"
    singular = "mass"
    per_object = "atom"
    missing_value_label = np.nan
    target_classes = [
        AtomGroup,
        ResidueGroup,
        SegmentGroup,
        Atom,
        Residue,
        Segment,
    ]
    transplants = defaultdict(list)
    dtype = np.float64

    groupdoc = """Mass of each component in the Group.

    If the Group is an AtomGroup, then the masses are for each atom. If the
    Group is a ResidueGroup or SegmentGroup, the masses are for each residue or
    segment, respectively. These are obtained by summation of the member atoms
    for each component.
    """

    singledoc = """Mass of the component."""

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)

    def get_residues(self, rg):
        resatoms = self.top.tt.residues2atoms_2d(rg.ix)

        if isinstance(rg._ix, numbers.Integral):
            masses = self.values[tuple(resatoms)].sum()
        else:
            masses = np.empty(len(rg))
            for i, row in enumerate(resatoms):
                masses[i] = self.values[row].sum()

        return masses

    def get_segments(self, sg):
        segatoms = self.top.tt.segments2atoms_2d(sg.ix)

        if isinstance(sg._ix, numbers.Integral):
            masses = self.values[tuple(segatoms)].sum()
        else:
            masses = np.array([self.values[row].sum() for row in segatoms])

        return masses

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_wrap_and_unwrap
    @check_atomgroup_not_empty
    def center_of_mass(group, wrap=False, unwrap=False, compound="group"):
        r"""Center of mass of (compounds of) the group

        .. math::
            \boldsymbol R = \frac{\sum_i m_i \boldsymbol r_i}{\sum m_i}

        where :math:`m_i` is the mass and :math:`\boldsymbol r_i` the
        position of atom :math:`i` in the given
        :class:`MDAnalysis.core.groups.AtomGroup`.
        Centers of mass per :class:`Residue`, :class:`Segment`, molecule, or
        fragment can be obtained by setting the `compound` parameter
        accordingly. If the masses of a compound sum up to zero, the
        center of mass coordinates of that compound will be ``nan`` (not a
        number).

        Parameters
        ----------
        wrap : bool, optional
            If ``True`` and `compound` is ``'group'``, move all atoms to the
            primary unit cell before calculation.
            If ``True`` and `compound` is not ``group``, the
            centers of mass of each compound will be calculated without moving
            any atoms to keep the compounds intact. Instead, the resulting
            center-of-mass position vectors will be moved to the primary unit
            cell after calculation.
        unwrap : bool, optional
            If ``True``, compounds will be unwrapped before computing their
            centers.
        compound : {'group', 'segments', 'residues', 'molecules', 'fragments'},\
                   optional
            If ``'group'``, the center of mass of all atoms in the group will
            be returned as a single position vector. Otherwise, the centers of
            mass of each :class:`Segment`, :class:`Residue`, molecule, or
            fragment will be returned as an array of position vectors, i.e. a 2d
            array.
            Note that, in any case, *only* the positions of :class:`Atoms<Atom>`
            *belonging to the group* will be taken into account.

        Returns
        -------
        center : numpy.ndarray
            Position vector(s) of the center(s) of mass of the group.
            If `compound` was set to ``'group'``, the output will be a single
            position vector.
            If `compound` was set to ``'segments'`` or ``'residues'``, the
            output will be a 2d coordinate array of shape ``(n, 3)`` where ``n``
            is the number of compounds.

        Note
        ----
        This method can only be accessed if the underlying topology has
        information about atomic masses.


        .. versionchanged:: 0.8
           Added `pbc` parameter
        .. versionchanged:: 0.19.0
           Added `compound` parameter
        .. versionchanged:: 0.20.0
           Added ``'molecules'`` and ``'fragments'`` compounds;
           added `unwrap` parameter
        .. versionchanged:: 2.1.0
           Renamed `pbc` kwarg to `wrap`. `pbc` is still accepted but
           is deprecated and will be removed in version 3.0.
        """
        atoms = group.atoms
        return atoms.center(
            weights=atoms.masses, wrap=wrap, compound=compound, unwrap=unwrap
        )

    transplants[GroupBase].append(("center_of_mass", center_of_mass))

    @warn_if_not_unique
    @check_atomgroup_not_empty
    def total_mass(group, compound="group"):
        r"""Total mass of (compounds of) the group.

        Computes the total mass of :class:`Atoms<Atom>` in the group.
        Total masses per :class:`Residue`, :class:`Segment`, molecule, or
        fragment can be obtained by setting the `compound` parameter
        accordingly.

        Parameters
        ----------
        compound : {'group', 'segments', 'residues', 'molecules', 'fragments'},\
                   optional
            If ``'group'``, the total mass of all atoms in the group will be
            returned as a single value. Otherwise, the total masses per
            :class:`Segment`, :class:`Residue`, molecule, or fragment will be
            returned as a 1d array.
            Note that, in any case, *only* the masses of :class:`Atoms<Atom>`
            *belonging to the group* will be taken into account.

        Returns
        -------
        float or numpy.ndarray
            Total mass of (compounds of) the group.
            If `compound` was set to ``'group'``, the output will be a single
            value. Otherwise, the output will be a 1d array of shape ``(n,)``
            where ``n`` is the number of compounds.


        .. versionchanged:: 0.20.0 Added `compound` parameter
        """
        return group.accumulate("masses", compound=compound)

    transplants[GroupBase].append(("total_mass", total_mass))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_wrap_and_unwrap
    @check_atomgroup_not_empty
    def moment_of_inertia(group, wrap=False, unwrap=False, compound="group"):
        pass

    transplants[GroupBase].append(("moment_of_inertia", moment_of_inertia))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_atomgroup_not_empty
    def radius_of_gyration(group, wrap=False, **kwargs):
        pass

    transplants[GroupBase].append(("radius_of_gyration", radius_of_gyration))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_atomgroup_not_empty
    def gyration_moments(group, wrap=False, unwrap=False, compound="group"):
        pass

    transplants[GroupBase].append(("gyration_moments", gyration_moments))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_atomgroup_not_empty
    def shape_parameter(group, wrap=False, unwrap=False, compound="group"):
        pass

    transplants[GroupBase].append(("shape_parameter", shape_parameter))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_wrap_and_unwrap
    @check_atomgroup_not_empty
    def asphericity(group, wrap=False, unwrap=False, compound="group"):
        pass

    transplants[GroupBase].append(("asphericity", asphericity))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_atomgroup_not_empty
    def principal_axes(group, wrap=False):
        pass

    transplants[GroupBase].append(("principal_axes", principal_axes))

    def align_principal_axis(group, axis, vector):
        pass

    transplants[GroupBase].append(
        ("align_principal_axis", align_principal_axis)
    )


class Charges(AtomAttr):
    attrname = "charges"
    singular = "charge"
    per_object = "atom"
    target_classes = [
        AtomGroup,
        ResidueGroup,
        SegmentGroup,
        Atom,
        Residue,
        Segment,
    ]
    transplants = defaultdict(list)
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)

    def get_residues(self, rg):
        resatoms = self.top.tt.residues2atoms_2d(rg.ix)

        if isinstance(rg._ix, numbers.Integral):
            charges = self.values[tuple(resatoms)].sum()
        else:
            charges = np.empty(len(rg))
            for i, row in enumerate(resatoms):
                charges[i] = self.values[row].sum()

        return charges

    def get_segments(self, sg):
        segatoms = self.top.tt.segments2atoms_2d(sg.ix)

        if isinstance(sg._ix, numbers.Integral):
            charges = self.values[tuple(segatoms)].sum()
        else:
            charges = np.array([self.values[row].sum() for row in segatoms])

        return charges

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_wrap_and_unwrap
    @check_atomgroup_not_empty
    def center_of_charge(group, wrap=False, unwrap=False, compound="group"):
        pass

    transplants[GroupBase].append(("center_of_charge", center_of_charge))

    @warn_if_not_unique
    @check_atomgroup_not_empty
    def total_charge(group, compound="group"):
        r"""Total charge of (compounds of) the group.

        Computes the total charge of :class:`Atoms<Atom>` in the group.
        Total charges per :class:`Residue`, :class:`Segment`, molecule, or
        fragment can be obtained by setting the `compound` parameter
        accordingly.

        Parameters
        ----------
        compound : {'group', 'segments', 'residues', 'molecules', 'fragments'},\
                   optional
            If 'group', the total charge of all atoms in the group will
            be returned as a single value. Otherwise, the total charges per
            :class:`Segment`, :class:`Residue`, molecule, or fragment
            will be returned as a 1d array.
            Note that, in any case, *only* the charges of :class:`Atoms<Atom>`
            *belonging to the group* will be taken into account.

        Returns
        -------
        float or numpy.ndarray
            Total charge of (compounds of) the group.
            If `compound` was set to ``'group'``, the output will be a single
            value. Otherwise, the output will be a 1d array of shape ``(n,)``
            where ``n`` is the number of compounds.


        .. versionchanged:: 0.20.0 Added `compound` parameter
        """
        return group.accumulate("charges", compound=compound)

    transplants[GroupBase].append(("total_charge", total_charge))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_wrap_and_unwrap
    def dipole_vector(
        group, wrap=False, unwrap=False, compound="group", center="mass"
    ):
        pass

    transplants[GroupBase].append(("dipole_vector", dipole_vector))

    def dipole_moment(group, **kwargs):
        pass

    transplants[GroupBase].append(("dipole_moment", dipole_moment))

    @warn_if_not_unique
    @_pbc_to_wrap
    @check_wrap_and_unwrap
    def quadrupole_tensor(
        group, wrap=False, unwrap=False, compound="group", center="mass"
    ):
        pass

    transplants[GroupBase].append(("quadrupole_tensor", quadrupole_tensor))

    def quadrupole_moment(group, **kwargs):
        pass

    transplants[GroupBase].append(("quadrupole_moment", quadrupole_moment))


class FormalCharges(AtomAttr):

    attrname = "formalcharges"
    singular = "formalcharge"
    per_object = "atom"
    dtype = int

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class Occupancies(AtomAttr):
    attrname = "occupancies"
    singular = "occupancy"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class AltLocs(AtomStringAttr):

    attrname = "altLocs"
    singular = "altLoc"
    per_object = "atom"
    dtype = object

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.array(["" for _ in range(na)], dtype=object)


class GBScreens(AtomAttr):

    attrname = "gbscreens"
    singular = "gbscreen"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class SolventRadii(AtomAttr):

    attrname = "solventradii"
    singular = "solventradius"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class NonbondedIndices(AtomAttr):

    attrname = "nbindices"
    singular = "nbindex"
    per_object = "atom"
    dtype = int

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na, dtype=np.int32)


class RMins(AtomAttr):

    attrname = "rmins"
    singular = "rmin"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class Epsilons(AtomAttr):

    attrname = "epsilons"
    singular = "epsilon"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class RMin14s(AtomAttr):

    attrname = "rmin14s"
    singular = "rmin14"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class Epsilon14s(AtomAttr):

    attrname = "epsilon14s"
    singular = "epsilon14"
    per_object = "atom"
    dtype = float

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na)


class Aromaticities(AtomAttr):

    attrname = "aromaticities"
    singular = "aromaticity"
    per_object = "atom"
    dtype = bool

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.zeros(na, dtype=bool)


class RSChirality(AtomAttr):

    attrname = "chiralities"
    singular = "chirality"
    dtype = "U1"


class ResidueAttr(TopologyAttr):
    attrname = "residueattrs"
    singular = "residueattr"
    target_classes = [AtomGroup, ResidueGroup, SegmentGroup, Atom, Residue]
    per_object = "residue"

    def get_atoms(self, ag):
        rix = self.top.tt.atoms2residues(ag.ix)
        return self.values[rix]

    def set_atoms(self, ag, values):
        raise _wronglevel_error(self, ag)

    def get_residues(self, rg):
        return self.values[rg.ix]

    @_check_length
    def set_residues(self, rg, values):
        self.values[rg.ix] = values

    def get_segments(self, sg):
        """By default, the values for each residue present in the set of
        segments are returned in a single array. This behavior can be overriden
        in child attributes.

        """
        rixs = self.top.tt.segments2residues_2d(sg.ix)
        return [self.values[rix] for rix in rixs]

    def set_segments(self, sg, values):
        raise _wronglevel_error(self, sg)


class ResidueStringAttr(_StringInternerMixin, ResidueAttr):
    @_check_length
    def set_residues(self, ag, values):
        return self._set_X(ag, values)

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.full(nr, "", dtype=object)


class Resids(ResidueAttr):

    attrname = "resids"
    singular = "resid"
    dtype = int

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.arange(1, nr + 1)


class Resnames(ResidueStringAttr):
    attrname = "resnames"
    singular = "resname"
    transplants = defaultdict(list)
    dtype = object

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.array(["" for _ in range(nr)], dtype=object)

    def sequence(self, **kwargs):
        pass

    transplants[ResidueGroup].append(("sequence", sequence))


class Resnums(ResidueAttr):
    attrname = "resnums"
    singular = "resnum"
    dtype = int

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.arange(1, nr + 1)


class ICodes(ResidueStringAttr):

    attrname = "icodes"
    singular = "icode"
    dtype = object


class Moltypes(ResidueStringAttr):

    attrname = "moltypes"
    singular = "moltype"
    dtype = object


class Molnums(ResidueAttr):

    attrname = "molnums"
    singular = "molnum"
    dtype = np.intp




class SegmentAttr(TopologyAttr):

    attrname = "segmentattrs"
    singular = "segmentattr"
    target_classes = [
        AtomGroup,
        ResidueGroup,
        SegmentGroup,
        Atom,
        Residue,
        Segment,
    ]
    per_object = "segment"

    def get_atoms(self, ag):
        six = self.top.tt.atoms2segments(ag.ix)
        return self.values[six]

    def set_atoms(self, ag, values):
        raise _wronglevel_error(self, ag)

    def get_residues(self, rg):
        six = self.top.tt.residues2segments(rg.ix)
        return self.values[six]

    def set_residues(self, rg, values):
        raise _wronglevel_error(self, rg)

    def get_segments(self, sg):
        return self.values[sg.ix]

    @_check_length
    def set_segments(self, sg, values):
        self.values[sg.ix] = values


class SegmentStringAttr(_StringInternerMixin, SegmentAttr):
    @_check_length
    def set_segments(self, ag, values):
        return self._set_X(ag, values)

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.full(ns, "", dtype=object)


class Segids(SegmentStringAttr):
    attrname = "segids"
    singular = "segid"
    transplants = defaultdict(list)
    dtype = object

    @staticmethod
    def _gen_initial_values(na, nr, ns):
        return np.array(["" for _ in range(ns)], dtype=object)


def _check_connection_values(func):
    pass


class _ConnectionTopologyAttrMeta(_TopologyAttrMeta):

    def __init__(cls, name, bases, classdict):
        super().__init__(name, bases, classdict)

        attrname = classdict.get("attrname")

        if attrname is not None:

            def intra_connection(self, ag):
                pass

            method = MethodType(intra_connection, cls)
            prop = property(method, None, None, method.__doc__)
            cls.transplants[AtomGroup].append((f"intra_{attrname}", prop))


class _Connection(AtomAttr, metaclass=_ConnectionTopologyAttrMeta):

    @_check_connection_values
    def __init__(self, values, types=None, guessed=False, order=None):
        self.values = values
        if types is None:
            types = [None] * len(values)
        self.types = types
        if guessed in (True, False):
            guessed = [guessed] * len(values)
        self._guessed = guessed
        if order is None:
            order = [None] * len(values)
        self.order = order
        self._cache = dict()

    def copy(self):
        """Return a deepcopy of this attribute"""
        return self.__class__(
            copy.copy(self.values),
            copy.copy(self.types),
            copy.copy(self._guessed),
            copy.copy(self.order),
        )

    def __len__(self):
        return len(self._bondDict)

    @property
    @cached("bd")
    def _bondDict(self):
        pass

    def set_atoms(self, ag):
        return NotImplementedError("Cannot set bond information")

    def get_atoms(self, ag):
        """
        Get connection values where the atom indices are in
        the given atomgroup.

        Parameters
        ----------
        ag : AtomGroup

        """
        try:
            unique_bonds = set(
                itertools.chain(*[self._bondDict[a] for a in ag.ix])
            )
        except TypeError:
            unique_bonds = self._bondDict[ag.ix]
        unique_bonds = np.array(sorted(unique_bonds), dtype=object)
        bond_idx, types, guessed, order = np.hsplit(unique_bonds, 4)
        bond_idx = np.array(bond_idx.ravel().tolist(), dtype=np.int32)
        types = types.ravel()
        guessed = guessed.ravel()
        order = order.ravel()
        return TopologyGroup(
            bond_idx, ag.universe, self.singular[:-1], types, guessed, order
        )

    @_check_connection_values
    def _add_bonds(self, values, types=None, guessed=True, order=None):
        if types is None:
            types = itertools.cycle((None,))
        if guessed in (True, False):
            guessed = itertools.cycle((guessed,))
        if order is None:
            order = itertools.cycle((None,))
        existing = set(self.values)
        for v, t, g, o in zip(values, types, guessed, order):
            if v not in existing:
                self.values.append(v)
                self.types.append(t)
                self._guessed.append(g)
                self.order.append(o)
        try:
            del self._cache["bd"]
        except KeyError:
            pass

    @_check_connection_values
    def _delete_bonds(self, values):
        """
        .. versionadded:: 1.0.0
        """

        to_check = set(values)
        self_values = set(self.values)
        if not to_check.issubset(self_values):
            missing = to_check - self_values
            indices = ", ".join(map(str, missing))
            raise ValueError(
                (
                    "Cannot delete nonexistent "
                    "{attrname} with atom indices:"
                    "{indices}"
                ).format(attrname=self.attrname, indices=indices)
            )
        idx = [i for i, x in enumerate(self.values) if x in to_check]
        for i in sorted(idx, reverse=True):
            del self.values[i]

        for attr in ("types", "_guessed", "order"):
            arr = np.array(getattr(self, attr), dtype="object")
            new = np.delete(arr, idx)
            setattr(self, attr, list(new))
        try:
            del self._cache["bd"]
        except KeyError:
            pass


class Bonds(_Connection):

    attrname = "bonds"
    singular = "bonds"
    transplants = defaultdict(list)
    _n_atoms = 2

    def bonded_atoms(self):
        pass

    transplants[Atom].append(
        (
            "bonded_atoms",
            property(bonded_atoms, None, None, bonded_atoms.__doc__),
        )
    )

    def fragindex(self):
        pass

    @cached("fragindices", universe_validation=True)
    def fragindices(self):
        pass

    def fragment(self):
        pass

    @cached("fragments", universe_validation=True)
    def fragments(self):
        pass

    def n_fragments(self):
        pass

    transplants[Atom].append(
        ("fragment", property(fragment, None, None, fragment.__doc__))
    )

    transplants[Atom].append(
        ("fragindex", property(fragindex, None, None, fragindex.__doc__))
    )

    transplants[AtomGroup].append(
        ("fragments", property(fragments, None, None, fragments.__doc__))
    )

    transplants[AtomGroup].append(
        ("fragindices", property(fragindices, None, None, fragindices.__doc__))
    )

    transplants[AtomGroup].append(
        ("n_fragments", property(n_fragments, None, None, n_fragments.__doc__))
    )


class UreyBradleys(_Connection):

    attrname = "ureybradleys"
    singular = "ureybradleys"
    transplants = defaultdict(list)
    _n_atoms = 2


class Angles(_Connection):

    attrname = "angles"
    singular = "angles"
    transplants = defaultdict(list)
    _n_atoms = 3


class Dihedrals(_Connection):

    attrname = "dihedrals"
    singular = "dihedrals"
    transplants = defaultdict(list)
    _n_atoms = 4


class Impropers(_Connection):

    attrname = "impropers"
    singular = "impropers"
    transplants = defaultdict(list)
    _n_atoms = 4


class CMaps(_Connection):

    attrname = "cmaps"
    singular = "cmaps"
    transplants = defaultdict(list)
    _n_atoms = 5
