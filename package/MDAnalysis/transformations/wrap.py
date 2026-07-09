

from ..lib._cutil import make_whole

from .base import TransformationBase


class wrap(TransformationBase):

    def __init__(
        self, ag, compound="atoms", max_threads=None, parallelizable=True
    ):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )

        self.ag = ag
        self.compound = compound



class unwrap(TransformationBase):

    def __init__(self, ag, max_threads=None, parallelizable=True):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )

        self.ag = ag

        try:
            self.ag.fragments
        except AttributeError:
            raise AttributeError("{} has no fragments".format(self.ag))

