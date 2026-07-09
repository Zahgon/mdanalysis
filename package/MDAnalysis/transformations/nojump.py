
import numpy as np
import warnings

from .base import TransformationBase
from ..due import due, Doi
from ..exceptions import NoDataError


class NoJump(TransformationBase):

    @due.dcite(
        Doi("10.1021/acs.jctc.2c00327"),
        description="Works through the orthogonal case for unwrapping, "
        "and proposes the non-orthogonal approach.",
        path=__name__,
    )
    def __init__(
        self,
        check_continuity=True,
        max_threads=None,
    ):
        super().__init__(max_threads=max_threads, parallelizable=False)
        self.prev = None
        self.old_frame = 0
        self.older_frame = "A"
        self.check_c = check_continuity

