
import numbers
import numpy as np
import functools

from ..lib import mdamath
from ..lib.util import cached
from ..lib import util
from ..lib import distances


@functools.total_ordering
class TopologyObject(object):

    __slots__ = ("_ix", "_u", "btype", "_bondtype", "_guessed", "order")

    def __init__(self, ix, universe, type=None, guessed=False, order=None):
        """Create a topology object

        Parameters
        ----------
        ix : numpy array
          indices of the Atoms
        universe : MDAnalysis.Universe
        type : optional
          Type of the bond
        guessed : optional
          If the Bond is guessed
        """
        self._ix = ix
        self._u = universe
        self._bondtype = type
        self._guessed = guessed
        self.order = order

    @property
    def atoms(self):
        """Atoms within this Bond"""
        return self._u.atoms[self._ix]

    @property
    def indices(self):
        pass


    @property
    def type(self):
        pass


    def __hash__(self):
        return hash((self._u, tuple(self.indices)))

    def __repr__(self):
        """Return representation in same order of AtomGroup indices"""
        return "<{cname} between: {conts}>".format(
            cname=self.__class__.__name__,
            conts=", ".join(["Atom {0}".format(i) for i in self.indices]),
        )

    def __contains__(self, other):
        """Check whether an atom is in this :class:`TopologyObject`"""
        return other in self.atoms

    def __eq__(self, other):
        """Check whether two bonds have identical contents"""
        if not self.universe == other.universe:
            return False
        return np.array_equal(self.indices, other.indices) or np.array_equal(
            self.indices[::-1], other.indices
        )

    def __ne__(self, other):
        return not self == other

    def __lt__(self, other):
        return tuple(self.indices) < tuple(other.indices)

    def __getitem__(self, item):
        """Can retrieve a given Atom from within"""
        return self.atoms[item]

    def __iter__(self):
        return iter(self.atoms)

    def __len__(self):
        return len(self._ix)


class Bond(TopologyObject):

    btype = "bond"

    def partner(self, atom):
        """Bond.partner(Atom)

        Returns
        -------
        the other :class:`~MDAnalysis.core.groups.Atom` in this
        bond
        """
        if atom == self.atoms[0]:
            return self.atoms[1]
        elif atom == self.atoms[1]:
            return self.atoms[0]
        else:
            raise ValueError("Unrecognised Atom")

    def length(self, pbc=True):
        pass

    value = length


class Angle(TopologyObject):

    btype = "angle"

    def angle(self, pbc=True):
        pass

    value = angle


class Dihedral(TopologyObject):

    btype = "dihedral"

    def dihedral(self, pbc=True):
        pass

    value = dihedral


class ImproperDihedral(Dihedral):

    btype = "improper"

    def improper(self):
        pass


class UreyBradley(TopologyObject):

    btype = "ureybradley"

    def partner(self, atom):
        """UreyBradley.partner(Atom)
        Returns
        -------
        the other :class:`~MDAnalysis.core.groups.Atom` in this
        interaction
        """
        if atom == self.atoms[0]:
            return self.atoms[1]
        elif atom == self.atoms[1]:
            return self.atoms[0]
        else:
            raise ValueError("Unrecognised Atom")

    def distance(self, pbc=True):
        pass

    value = distance


class CMap(TopologyObject):

    btype = "cmap"


class TopologyDict(object):

    def __init__(self, topologygroup):
        if not isinstance(topologygroup, TopologyGroup):
            raise TypeError("Can only construct from TopologyGroup")

        self.dict = dict()
        self._u = topologygroup.universe
        self.toptype = topologygroup.btype

        for b in topologygroup:
            btype = b.type
            try:
                self.dict[btype] += [b]
            except KeyError:
                self.dict[btype] = [b]

        if self.dict and isinstance(list(self.dict.keys())[0], tuple):
            self._removeDupes()

    def _removeDupes(self):
        """Sorts through contents and makes sure that there are
        no duplicate keys (through type reversal)
        """
        newdict = dict()

        for k in self.dict:
            if not k[::-1] in newdict:
                newdict[k] = self.dict[k]
            else:
                newdict[k[::-1]] += self.dict[k]

        self.dict = newdict


    def __len__(self):
        """Returns the number of types of bond in the topology dictionary"""
        return len(self.dict.keys())

    def keys(self):
        """Returns a list of the different types of available bonds"""
        return self.dict.keys()

    def __iter__(self):
        """Iterator over keys in this dictionary"""
        return iter(self.dict)

    def __repr__(self):
        return "<TopologyDict with {num} unique {type}s>".format(
            num=len(self), type=self.toptype
        )

    def __getitem__(self, key):
        """Returns a TopologyGroup matching the criteria if possible,
        otherwise returns ``None``
        """
        if key in self:
            if key in self.dict:
                selection = self.dict[key]
            else:
                selection = self.dict[key[::-1]]

            bix = np.vstack([s.indices for s in selection])

            return TopologyGroup(bix, self._u, btype=self.toptype)
        else:
            raise KeyError(key)

    def __contains__(self, other):
        """
        Returns boolean on whether a given type exists within this dictionary

        For topology groups the key (1,2,3) is considered the same as (3,2,1)
        """
        return other in self.dict or other[::-1] in self.dict


_BTYPE_TO_SHAPE = {
    "bond": 2,
    "ureybradley": 2,
    "angle": 3,
    "dihedral": 4,
    "improper": 4,
    "cmap": 5,
}


class TopologyGroup(object):

    def __init__(
        self,
        bondidx,
        universe,
        btype=None,
        type=None,
        guessed=None,
        order=None,
    ):
        if btype is None:
            self.btype = {2: "bond", 3: "angle", 4: "dihedral"}[
                len(bondidx[0])
            ]
        elif btype in _BTYPE_TO_SHAPE:
            self.btype = btype
        else:
            raise ValueError(
                "Unsupported btype, use one of '{}'"
                "".format(", ".join(_BTYPE_TO_SHAPE))
            )

        bondidx = np.asarray(bondidx)
        nbonds = len(bondidx)
        if type is None:
            type = np.repeat(None, nbonds)
        if guessed is None:
            guessed = np.repeat(True, nbonds)
        elif guessed is True or guessed is False:
            guessed = np.repeat(guessed, nbonds)
        else:
            guessed = np.asarray(guessed, dtype=bool)
        if order is None:
            order = np.repeat(None, nbonds)

        if nbonds > 0:
            uniq, uniq_idx = util.unique_rows(bondidx, return_index=True)

            self._bix = uniq
            self._bondtypes = type[uniq_idx]
            self._guessed = guessed[uniq_idx]
            self._order = order[uniq_idx]

            self._ags = [
                universe.atoms[self._bix[:, i]]
                for i in range(self._bix.shape[1])
            ]
        else:
            self._bix = np.array([])
            self._bondtypes = np.array([])
            self._guessed = np.array([])
            self._order = np.array([])
            self._ags = []
        self._u = universe

        self._cache = dict()  # used for topdict saving

    @property
    def universe(self):
        pass

    def select_bonds(self, selection):
        pass

    selectBonds = select_bonds

    def types(self):
        """Return a list of the bond types in this TopologyGroup

        .. versionadded 0.9.0
        """
        return list(self.topDict.keys())

    @property
    @cached("dict")
    def topDict(self):
        pass

    def atomgroup_intersection(self, ag, **kwargs):
        """Retrieve all bonds from within this TopologyGroup that are within
        the AtomGroup which is passed.

        Parameters
        ----------
        ag : AtomGroup
            The `:class:~MDAnalysis.core.groups.AtomGroup` to intersect
            with.
        strict : bool
            Only retrieve bonds which are completely contained within the
            AtomGroup. [``False``]


        .. versionadded:: 0.9.0
        """
        if not self:
            return self

        func = np.all if kwargs.get("strict", False) else np.any

        atom_idx = ag.indices
        seen = [np.isin(col, atom_idx) for col in self._bix.T]

        mask = func(seen, axis=0)

        return self[mask]

    @property
    def indices(self):
        pass

    def to_indices(self):
        """Return a data structure with atom indices describing the bonds.

        This format should be identical to the original contents of the
        entries in universe._topology.
        Note that because bonds are sorted as they are initialised, the order
        that atoms are defined in each entry might be reversed.

        Returns
        -------
        indices : tuple
            A tuple of tuples which define the contents of this
            TopologyGroup in terms of the atom numbers.  (0 based
            index within u.atoms)

        .. versionadded:: 0.9.0
        .. versionchanged:: 0.10.0
           Renamed from "dump_contents" to "to_indices"

        """
        return self.indices

    dump_contents = to_indices

    def __len__(self):
        """Number of bonds in the topology group"""
        return self._bix.shape[0]

    def __add__(self, other):
        """Combine two TopologyGroups together.

        Can combined two TopologyGroup of the same type, or add a single
        TopologyObject to a TopologyGroup.
        """
        if not isinstance(other, (TopologyObject, TopologyGroup)):
            raise TypeError(
                "Can only combine TopologyObject or "
                "TopologyGroup to TopologyGroup, not {0}"
                "".format(type(other))
            )

        if not other:  # adding empty TG to me
            return self
        if not self:
            if isinstance(other, TopologyObject):
                return TopologyGroup(
                    other.indices[None, :],
                    other.universe,
                    btype=other.btype,
                    type=np.array([other._bondtype]),
                    guessed=np.array([other.is_guessed]),
                    order=np.array([other.order]),
                )
            else:
                return TopologyGroup(
                    other.indices,
                    other.universe,
                    btype=other.btype,
                    type=other._bondtypes,
                    guessed=other._guessed,
                    order=other._order,
                )
        else:
            if not other.btype == self.btype:
                raise TypeError(
                    "Cannot add different types of " "TopologyObjects together"
                )
            if isinstance(other, TopologyObject):
                return TopologyGroup(
                    np.concatenate([self.indices, other.indices[None, :]]),
                    self.universe,
                    btype=self.btype,
                    type=np.concatenate(
                        [self._bondtypes, np.array([other._bondtype])]
                    ),
                    guessed=np.concatenate(
                        [self._guessed, np.array([other.is_guessed])]
                    ),
                    order=np.concatenate(
                        [self._order, np.array([other.order])]
                    ),
                )
            else:
                return TopologyGroup(
                    np.concatenate([self.indices, other.indices]),
                    self.universe,
                    btype=self.btype,
                    type=np.concatenate([self._bondtypes, other._bondtypes]),
                    guessed=np.concatenate([self._guessed, other._guessed]),
                    order=np.concatenate([self._order, other._order]),
                )

    def __getitem__(self, item):
        """Returns a particular bond as single object or a subset of
        this TopologyGroup as another TopologyGroup

        .. versionchanged:: 0.10.0
           Allows indexing via boolean numpy array
        """
        if isinstance(item, numbers.Integral):
            outclass = {
                "bond": Bond,
                "angle": Angle,
                "dihedral": Dihedral,
                "improper": ImproperDihedral,
                "ureybradley": UreyBradley,
                "cmap": CMap,
            }[self.btype]
            return outclass(
                self._bix[item],
                self._u,
                type=self._bondtypes[item],
                guessed=self._guessed[item],
                order=self._order[item],
            )
        else:
            return self.__class__(
                self._bix[item],
                self._u,
                btype=self.btype,
                type=self._bondtypes[item],
                guessed=self._guessed[item],
                order=self._order[item],
            )

    def __contains__(self, item):
        """Tests if this TopologyGroup contains a bond"""
        return item.indices in self._bix

    def __repr__(self):
        return "<TopologyGroup containing {num} {type}s>".format(
            num=len(self), type=self.btype
        )

    def __eq__(self, other):
        """Test if contents of TopologyGroups are equal"""
        return np.array_equal(self.indices, other.indices)

    def __ne__(self, other):
        return not self == other

    def __nonzero__(self):
        return not len(self) == 0

    @property
    def atom1(self):
        pass

    @property
    def atom2(self):
        pass

    @property
    def atom3(self):
        pass

    @property
    def atom4(self):
        pass

    def values(self, **kwargs):
        """Return the size of each object in this Group

        :Keywords:
           *pbc*
              apply periodic boundary conditions when calculating distance
              [``False``]
           *result*
              allows a predefined results array to be used,
              note that this will be overwritten

        .. versionadded:: 0.11.0
        """
        if self.btype == "bond":
            return self.bonds(**kwargs)
        elif self.btype == "angle":
            return self.angles(**kwargs)
        elif self.btype == "dihedral":
            return self.dihedrals(**kwargs)
        elif self.btype == "improper":
            return self.dihedrals(**kwargs)

    def _calc_connection_values(self, func, *btypes, result=None, pbc=False):
        if not any(self.btype == btype for btype in btypes):
            strbtype = "' or '".join(btypes)
            raise TypeError(f"TopologyGroup is not of type '{strbtype}'")
        if not result:
            result = np.zeros(len(self), np.float64)
        box = None if not pbc else self._ags[0].dimensions
        positions = [ag.positions for ag in self._ags]
        return func(*positions, box=box, result=result)

    def bonds(self, pbc=False, result=None):
        """Calculates the distance between all bonds in this TopologyGroup

        :Keywords:
           *pbc*
              apply periodic boundary conditions when calculating distance
              [False]
           *result*
              allows a predefined results array to be used,
              note that this will be overwritten

        Uses cython implementation
        """
        return self._calc_connection_values(
            distances.calc_bonds, "bond", pbc=pbc, result=result
        )

    def angles(self, result=None, pbc=False):
        """Calculates the angle in radians formed between a bond
        between atoms 1 and 2 and a bond between atoms 2 & 3

        Parameters
        ----------
        result : array_like
            allows a predefined results array to be used, note that this
            will be overwritten
        pbc : bool
            apply periodic boundary conditions when calculating angles
            [``False``] this is important when connecting vectors between
            atoms might require minimum image convention

        Returns
        -------
        angles : ndarray

        .. versionchanged :: 0.9.0
           Added *pbc* option (default ``False``)

        """
        return self._calc_connection_values(
            distances.calc_angles, "angle", pbc=pbc, result=result
        )

    def dihedrals(self, result=None, pbc=False):
        """Calculate the dihedral angle in radians for this topology
        group.

        Defined as the angle between a plane formed by atoms 1, 2 and
        3 and a plane formed by atoms 2, 3 and 4.

        Parameters
        ----------
        result : array_like
            allows a predefined results array to be used, note that this
            will be overwritten
        pbc : bool
            apply periodic boundary conditions when calculating angles
            [``False``] this is important when connecting vectors between
            atoms might require minimum image convention

        Returns
        -------
        angles : ndarray

        .. versionchanged:: 0.9.0
           Added *pbc* option (default ``False``)
        """
        return self._calc_connection_values(
            distances.calc_dihedrals,
            "dihedral",
            "improper",
            pbc=pbc,
            result=result,
        )
