
import numpy as np
from functools import partial

from .base import TransformationBase


class translate(TransformationBase):

    def __init__(self, vector, max_threads=None, parallelizable=True):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )

        self.vector = vector

        if len(self.vector) > 2:
            self.vector = np.float32(self.vector)
        else:
            raise ValueError("{} vector is too short".format(self.vector))



class center_in_box(TransformationBase):

    def __init__(
        self,
        ag,
        center="geometry",
        point=None,
        wrap=False,
        max_threads=None,
        parallelizable=True,
    ):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )

        self.ag = ag
        self.center = center
        self.point = point
        self.wrap = wrap

        pbc_arg = self.wrap
        if self.point:
            self.point = np.asarray(self.point, np.float32)
            if self.point.shape != (3,) and self.point.shape != (1, 3):
                raise ValueError("{} is not a valid point".format(self.point))
        try:
            if self.center == "geometry":
                self.center_method = partial(
                    self.ag.center_of_geometry, wrap=pbc_arg
                )
            elif self.center == "mass":
                self.center_method = partial(
                    self.ag.center_of_mass, wrap=pbc_arg
                )
            else:
                raise ValueError(f"{self.center} is valid for center")
        except AttributeError:
            if self.center == "mass":
                errmsg = f"{self.ag} is not an AtomGroup object with masses"
                raise AttributeError(errmsg) from None
            else:
                raise ValueError(
                    f"{self.ag} is not an AtomGroup object"
                ) from None

