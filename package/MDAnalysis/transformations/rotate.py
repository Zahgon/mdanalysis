
import numpy as np
from functools import partial

from ..lib.transformations import rotation_matrix
from ..lib.util import get_weights

from .base import TransformationBase


class rotateby(TransformationBase):

    def __init__(
        self,
        angle,
        direction,
        point=None,
        ag=None,
        weights=None,
        wrap=False,
        max_threads=1,
        parallelizable=True,
    ):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )

        self.angle = angle
        self.direction = direction
        self.point = point
        self.ag = ag
        self.weights = weights
        self.wrap = wrap

        self.angle = np.deg2rad(self.angle)
        try:
            self.direction = np.asarray(self.direction, np.float32)
            if self.direction.shape != (3,) and self.direction.shape != (1, 3):
                raise ValueError(
                    "{} is not a valid direction".format(self.direction)
                )
            self.direction = self.direction.reshape(
                3,
            )
        except ValueError:
            raise ValueError(
                f"{self.direction} is not a valid direction"
            ) from None
        if self.point is not None:
            self.point = np.asarray(self.point, np.float32)
            if self.point.shape != (3,) and self.point.shape != (1, 3):
                raise ValueError("{} is not a valid point".format(self.point))
            self.point = self.point.reshape(
                3,
            )
        elif self.ag:
            try:
                self.atoms = self.ag.atoms
            except AttributeError:
                raise ValueError(
                    f"{self.ag} is not an AtomGroup object"
                ) from None
            else:
                try:
                    self.weights = get_weights(
                        self.atoms, weights=self.weights
                    )
                except (ValueError, TypeError):
                    errmsg = (
                        "weights must be {'mass', None} or an iterable "
                        "of the same size as the atomgroup."
                    )
                    raise TypeError(errmsg) from None
            self.center_method = partial(
                self.atoms.center, self.weights, wrap=self.wrap
            )
        else:
            raise ValueError("A point or an AtomGroup must be specified")

