

import numpy as np
import logging
from ..due import due, Doi
from .base import AnalysisBase, ProgressBar
from ..core import groups
import collections

logger = logging.getLogger("MDAnalysis.analysis.msd")

due.cite(
    Doi("10.21105/joss.00877"),
    description="Mean Squared Displacements with tidynamics",
    path="MDAnalysis.analysis.msd",
    cite_module=True,
)
due.cite(
    Doi("10.1051/sfn/201112010"),
    description="FCA fast correlation algorithm",
    path="MDAnalysis.analysis.msd",
    cite_module=True,
)
del Doi


class EinsteinMSD(AnalysisBase):

    def __init__(
        self,
        u,
        select="all",
        msd_type="xyz",
        fft=True,
        non_linear=False,
        **kwargs,
    ):
        if isinstance(u, groups.UpdatingAtomGroup):
            raise TypeError(
                "UpdatingAtomGroups are not valid for MSD computation"
            )

        super(EinsteinMSD, self).__init__(u.universe.trajectory, **kwargs)

        self.select = select
        self.msd_type = msd_type
        self._parse_msd_type()
        self.fft = fft
        self.non_linear = non_linear

        self.ag = u.select_atoms(self.select)
        self.n_particles = len(self.ag)
        self._position_array = None

        self.results.msds_by_particle = None
        self.results.timeseries = None
        self.results.delta_t_values = None


    def _parse_msd_type(self):
        r"""Sets up the desired dimensionality of the MSD."""
        keys = {
            "x": [0],
            "y": [1],
            "z": [2],
            "xy": [0, 1],
            "xz": [0, 2],
            "yz": [1, 2],
            "xyz": [0, 1, 2],
        }

        try:
            self._dim = keys[self.msd_type.lower()]
        except (AttributeError, KeyError):
            raise ValueError(
                f"Invalid msd_type {self.msd_type}, must be a string and one of: xyz, xy, xz, yz, x, y, z"
            )

        self.dim_fac = len(self._dim)

    def _single_frame(self):
        pass

    def _conclude(self):
        delta_time = np.diff(self.times)

        if self.non_linear or (
            len(delta_time) > 1
            and not (np.allclose(delta_time, delta_time[0]))
        ):
            self._conclude_non_linear()
        else:
            if self.fft:
                self._conclude_fft()
            else:
                self._conclude_simple()

    def _conclude_simple(self):
        r"""Calculates the MSD via the simple "windowed" algorithm."""
        lagtimes = np.arange(1, self.n_frames)
        positions = self._position_array.astype(np.float64)
        for lag in ProgressBar(
            lagtimes,
            verbose=self._verbose,
            desc="Calculating MSD for lagtimes",
        ):
            disp = positions[:-lag, :, :] - positions[lag:, :, :]
            sqdist = np.square(disp).sum(axis=-1)
            self.results.msds_by_particle[lag, :] = np.mean(sqdist, axis=0)
        self.results.timeseries = self.results.msds_by_particle.mean(axis=1)
        self.results.delta_t_values = np.arange(self.n_frames) * (
            self.times[1] - self.times[0]
        )

    def _conclude_fft(self):  # with FFT, np.float64 bit prescision required.
        r"""Calculates the MSD via the FCA fast correlation algorithm."""
        try:
            import tidynamics
        except ImportError:
            raise ImportError(
                """ERROR --- tidynamics was not found!

                tidynamics is required to compute an FFT based MSD (default)

                try installing it using pip eg:

                    pip install tidynamics

                or set fft=False"""
            )

        positions = self._position_array.astype(np.float64)
        for n in ProgressBar(
            range(self.n_particles),
            verbose=self._verbose,
            desc="Calculating MSD with FFT per particle",
        ):
            self.results.msds_by_particle[:, n] = tidynamics.msd(
                positions[:, n, :]
            )
        self.results.timeseries = self.results.msds_by_particle.mean(axis=1)
        self.results.delta_t_values = np.arange(self.n_frames) * (
            self.times[1] - self.times[0]
        )

    def _conclude_non_linear(self):

        n_frames = self.n_frames
        n_atoms = self.n_particles
        positions = self._position_array.astype(np.float64)
        msd_dict = collections.defaultdict(list)
        msds_by_particle_dict = collections.defaultdict(list)

        for i in range(n_frames):
            for j in range(i + 1, n_frames):
                delta_t = self.times[j] - self.times[i]
                disp = positions[j] - positions[i]
                squared_disp = np.sum(disp**2, axis=1)
                msd = np.mean(squared_disp)
                msd_dict[delta_t].append(msd)
                msds_by_particle_dict[delta_t].append(squared_disp)

        msd_dict[0] = [0]
        msds_by_particle_dict[0.0] = [np.zeros(n_atoms)]

        delta_t_values = sorted(msd_dict.keys())
        avg_msds = [np.mean(msd_dict[dt]) for dt in delta_t_values]
        msds_by_particle_array = np.zeros((len(delta_t_values), n_atoms))
        for idx, dt in enumerate(delta_t_values):
            arr = np.vstack(msds_by_particle_dict[dt])
            msds_by_particle_array[idx, :] = np.mean(arr, axis=0)

        self.results.timeseries = np.array(avg_msds)
        self.results.delta_t_values = np.array(delta_t_values)
        self.results.msds_by_particle = msds_by_particle_array
