
import os
import errno
import warnings
import bz2
import functools

import numpy as np

import logging

import MDAnalysis
import MDAnalysis.lib.distances
from MDAnalysis.lib.util import openany
from MDAnalysis.analysis.distances import distance_array
from MDAnalysis.core.groups import AtomGroup, UpdatingAtomGroup
from .base import AnalysisBase, ResultsGroup

logger = logging.getLogger("MDAnalysis.analysis.contacts")


def soft_cut_q(r, r0, beta=5.0, lambda_constant=1.8):
    pass


def hard_cut_q(r, cutoff):
    pass


def radius_cut_q(r, r0, radius):
    pass


def contact_matrix(d, radius, out=None):
    """calculate contacts from distance matrix

    Parameters
    ----------
    d : array-like
        distance matrix
    radius : float
        distance below which a contact is formed.
    out : array (optional)
        If `out` is supplied as a pre-allocated array of the correct
        shape then it is filled instead of allocating a new one in
        order to increase performance.

    Returns
    -------
    contacts : ndarray
        boolean array of formed contacts
    """
    if out is not None:
        out[:] = d <= radius
    else:
        out = d <= radius
    return out


class Contacts(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return (
            "serial",
            "multiprocessing",
            "dask",
        )

    def __init__(
        self,
        u,
        select,
        refgroup,
        method="hard_cut",
        radius=4.5,
        pbc=True,
        kwargs=None,
        **basekwargs,
    ):
        """
        Parameters
        ----------
        u : Universe
            trajectory
        select : tuple(AtomGroup, AtomGroup) | tuple(string, string)
            two contacting groups that change over time
        refgroup : tuple(AtomGroup, AtomGroup)
            two contacting atomgroups in their reference conformation. This
            can also be a list of tuples containing different atom groups
        radius : float, optional (4.5 Angstroms)
            radius within which contacts exist in refgroup
        method : string | callable (optional)
            Can either be one of ``['hard_cut' , 'soft_cut', 'radius_cut']`` or a callable
            with call signature ``func(r, r0, **kwargs)`` (the "Contacts API").
        pbc : bool (optional)
            Uses periodic boundary conditions to calculate distances if set to ``True``; the
            default is ``True``.
        kwargs : dict, optional
            dictionary of additional kwargs passed to `method`. Check
            respective functions for reasonable values.
        verbose : bool (optional)
             Show detailed progress of the calculation if set to ``True``; the
             default is ``False``.

        Attributes
        ----------
        n_initial_contacts : int
             Total number of initial contacts.
        r0 : list[numpy.ndarray]
             List of distance arrays between reference groups.

        Notes
        -----

        .. versionchanged:: 1.0.0
           Changed `selection` keyword to `select`
        """
        self.u = u
        super(Contacts, self).__init__(self.u.trajectory, **basekwargs)

        self.fraction_kwargs = kwargs if kwargs is not None else {}

        if method == "hard_cut":
            self.fraction_contacts = hard_cut_q
        elif method == "soft_cut":
            self.fraction_contacts = soft_cut_q
        elif method == "radius_cut":
            self.fraction_contacts = functools.partial(
                radius_cut_q, radius=radius
            )
        else:
            if not callable(method):
                raise ValueError("method has to be callable")
            self.fraction_contacts = method

        self.select = select

        self.grA, self.grB = (self._get_atomgroup(u, sel) for sel in select)

        self.pbc = pbc

        self.r0 = []
        self.initial_contacts = []

        self._get_box = functools.partial(self._get_box_func, pbc=self.pbc)

        if isinstance(refgroup[0], AtomGroup):
            refA, refB = refgroup
            self.r0.append(
                distance_array(
                    refA.positions,
                    refB.positions,
                    box=self._get_box(refA.universe),
                )
            )
            self.initial_contacts.append(contact_matrix(self.r0[-1], radius))

        else:
            for refA, refB in refgroup:
                self.r0.append(
                    distance_array(
                        refA.positions,
                        refB.positions,
                        box=self._get_box(refA.universe),
                    )
                )
                self.initial_contacts.append(
                    contact_matrix(self.r0[-1], radius)
                )

        self.n_initial_contacts = self.initial_contacts[0].sum()

    @staticmethod
    def _get_atomgroup(u, sel):
        select_error_message = (
            "selection must be either string or a "
            "static AtomGroup. Updating AtomGroups "
            "are not supported."
        )
        if isinstance(sel, str):
            return u.select_atoms(sel)
        elif isinstance(sel, AtomGroup):
            if isinstance(sel, UpdatingAtomGroup):
                raise TypeError(select_error_message)
            else:
                return sel
        else:
            raise TypeError(select_error_message)

    @staticmethod
    def _get_box_func(ts, pbc):
        pass



    @property
    def timeseries(self):
        wmsg = (
            "The `timeseries` attribute was deprecated in MDAnalysis "
            "2.0.0 and will be removed in MDAnalysis 3.0.0. Please use "
            "`results.timeseries` instead"
        )
        warnings.warn(wmsg, DeprecationWarning)
        return self.results.timeseries

    def _get_aggregator(self):
        return ResultsGroup(lookup={"timeseries": ResultsGroup.ndarray_vstack})


def _new_selections(u_orig, selections, frame):
    pass


def q1q2(u, select="all", radius=4.5):
    pass
