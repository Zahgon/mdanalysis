
import numpy as np
import warnings

from .base import TransformationBase


class PositionAverager(TransformationBase):

    def __init__(
        self,
        avg_frames,
        check_reset=True,
        max_threads=None,
        parallelizable=False,
    ):
        super().__init__(
            max_threads=max_threads, parallelizable=parallelizable
        )
        self.avg_frames = avg_frames
        self.check_reset = check_reset
        self.current_avg = 0
        self.resetarrays()
        self.current_frame = 0

    def resetarrays(self):
        self.idx_array = np.empty(self.avg_frames)
        self.idx_array[:] = np.nan



