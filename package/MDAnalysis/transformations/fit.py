
import numpy as np

from ..analysis import align
from ..lib.transformations import euler_from_matrix, euler_matrix

from .base import TransformationBase


class fit_translation(TransformationBase):

    def __init__(
        self,
        ag,
        reference,
        plane=None,
        weights=None,
        max_threads=None,
        parallelizable=True,
    ):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )

        self.ag = ag
        self.reference = reference
        self.plane = plane
        self.weights = weights

        if self.plane is not None:
            axes = {"yz": 0, "xz": 1, "xy": 2}
            try:
                self.plane = axes[self.plane]
            except (TypeError, KeyError):
                raise ValueError(
                    f"{self.plane} is not a valid plane"
                ) from None
        try:
            if self.ag.atoms.n_residues != self.reference.atoms.n_residues:
                errmsg = (
                    f"{self.ag} and {self.reference} have mismatched"
                    f"number of residues"
                )

                raise ValueError(errmsg)
        except AttributeError:
            errmsg = (
                f"{self.ag} or {self.reference} is not valid"
                f"Universe/AtomGroup"
            )
            raise AttributeError(errmsg) from None
        self.ref, self.mobile = align.get_matching_atoms(
            self.reference.atoms, self.ag.atoms
        )
        self.weights = align.get_weights(self.ref.atoms, weights=self.weights)
        self.ref_com = self.ref.center(self.weights)



class fit_rot_trans(TransformationBase):

    def __init__(
        self,
        ag,
        reference,
        plane=None,
        weights=None,
        max_threads=1,
        parallelizable=True,
    ):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )

        self.ag = ag
        self.reference = reference
        self.plane = plane
        self.weights = weights

        if self.plane is not None:
            axes = {"yz": 0, "xz": 1, "xy": 2}
            try:
                self.plane = axes[self.plane]
            except (TypeError, KeyError):
                raise ValueError(
                    f"{self.plane} is not a valid plane"
                ) from None
        try:
            if self.ag.atoms.n_residues != self.reference.atoms.n_residues:
                errmsg = (
                    f"{self.ag} and {self.reference} have mismatched "
                    f"number of residues"
                )
                raise ValueError(errmsg)
        except AttributeError:
            errmsg = (
                f"{self.ag} or {self.reference} is not valid "
                f"Universe/AtomGroup"
            )
            raise AttributeError(errmsg) from None
        self.ref, self.mobile = align.get_matching_atoms(
            self.reference.atoms, self.ag.atoms
        )
        self.weights = align.get_weights(self.ref.atoms, weights=self.weights)
        self.ref_com = self.ref.center(self.weights)
        self.ref_coordinates = self.ref.atoms.positions - self.ref_com

