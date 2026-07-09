import numpy as np
import scipy.optimize
import warnings

from MDAnalysis.lib._cutil import _in2d
from MDAnalysis.lib.log import ProgressBar
from MDAnalysis.lib.distances import capped_distance, calc_angles, calc_bonds
from MDAnalysis.core.groups import requires

from MDAnalysis.due import due, Doi

due.cite(
    Doi("10.1063/1.4922445"),
    description="Hydrogen bonding autocorrelation time",
    path="MDAnalysis.analysis.hydrogenbonds.hbond_autocorrel",
)
del Doi


@requires("bonds")
def find_hydrogen_donors(hydrogens):
    """Returns the donor atom for each hydrogen

    Parameters
    ----------
    hydrogens : AtomGroup
      the hydrogens that will form hydrogen bonds

    Returns
    -------
    donors : AtomGroup
      the donor atom for each hydrogen, found via bond information


    .. versionadded:: 0.20.0
    """
    return sum(h.bonded_atoms[0] for h in hydrogens)


class HydrogenBondAutoCorrel(object):

    def __init__(
        self,
        universe,
        hydrogens=None,
        acceptors=None,
        donors=None,
        bond_type=None,
        exclusions=None,
        angle_crit=130.0,
        dist_crit=3.0,  # geometric criteria
        sample_time=100,  # expected length of the decay in ps
        time_cut=None,  # cutoff time for intermittent hbonds
        nruns=1,  # number of times to iterate through the trajectory
        nsamples=50,  # number of different points to sample in a run
        pbc=True,
    ):


        self.u = universe
        try:
            self.u.trajectory[0]
        except Exception:
            raise ValueError("Trajectory must support slicing") from None

        self.h = hydrogens
        self.a = acceptors
        self.d = donors
        if not len(self.h) == len(self.d):
            raise ValueError(
                "Donors and Hydrogen groups must be identical "
                "length.  Try using `find_hydrogen_donors`."
            )

        if exclusions is not None:
            if len(exclusions[0]) != len(exclusions[1]):
                raise ValueError(
                    "'exclusion' must be two arrays of identical length"
                )
            self.exclusions = np.column_stack(
                (exclusions[0], exclusions[1])
            ).astype(np.intp)
        else:
            self.exclusions = None

        self.bond_type = bond_type
        if self.bond_type not in ["continuous", "intermittent"]:
            raise ValueError(
                "bond_type must be either 'continuous' or 'intermittent'"
            )

        self.a_crit = np.deg2rad(angle_crit)
        self.d_crit = dist_crit
        self.pbc = pbc
        self.sample_time = sample_time
        self.nruns = nruns
        self.nsamples = nsamples
        self._slice_traj(sample_time)
        self.time_cut = time_cut

        self.solution = {
            "results": None,  # Raw results
            "time": None,  # Time axis of raw results
            "fit": None,  # coefficients for fit
            "tau": None,  # integral of exponential fit
            "estimate": None,  # y values of fit against time
        }

    def _slice_traj(self, sample_time):
        """Set up start and end points in the trajectory for the
        different passes
        """
        dt = self.u.trajectory.dt  # frame step size in time
        req_frames = int(sample_time / dt)  # the number of frames required

        n_frames = len(self.u.trajectory)
        if req_frames > n_frames:
            warnings.warn(
                "Number of required frames ({}) greater than the"
                " number of frames in trajectory ({})".format(
                    req_frames, n_frames
                ),
                RuntimeWarning,
            )

        numruns = self.nruns
        if numruns > n_frames:
            numruns = n_frames
            warnings.warn(
                "Number of runs ({}) greater than the number of"
                " frames in trajectory ({})".format(self.nruns, n_frames),
                RuntimeWarning,
            )

        self._starts = np.arange(0, n_frames, n_frames / numruns, dtype=int)
        self._stops = np.clip(self._starts + req_frames, 0, n_frames)

        self._skip = req_frames // self.nsamples
        if self._skip == 0:  # If nsamples > req_frames
            warnings.warn(
                "Desired number of sample points too high, using {0}".format(
                    req_frames
                ),
                RuntimeWarning,
            )
            self._skip = 1

    def run(self, force=False):
        """Run all the required passes

        Parameters
        ----------
        force : bool, optional
            Will overwrite previous results if they exist
        """
        if self.solution["results"] is not None and not force:
            return

        main_results = np.zeros_like(
            np.arange(self._starts[0], self._stops[0], self._skip),
            dtype=np.float32,
        )
        counter = np.zeros_like(main_results, dtype=np.float32)

        for i, (start, stop) in ProgressBar(
            enumerate(zip(self._starts, self._stops)),
            total=self.nruns,
            desc="Performing run",
        ):

            results = self._single_run(int(start), int(stop))

            nresults = len(results)
            if nresults == len(main_results):
                main_results += results
                counter += 1.0
            else:
                main_results[:nresults] += results
                counter[:nresults] += 1.0

        main_results /= counter

        self.solution["time"] = (
            np.arange(len(main_results), dtype=np.float32)
            * self.u.trajectory.dt
            * self._skip
        )
        self.solution["results"] = main_results

    def _single_run(self, start, stop):
        """Perform a single pass of the trajectory"""
        self.u.trajectory[start]

        box = self.u.dimensions if self.pbc else None

        pair = capped_distance(
            self.h.positions,
            self.a.positions,
            max_cutoff=self.d_crit,
            box=box,
            return_distances=False,
        )
        if self.exclusions is not None:
            pair = pair[~_in2d(pair, self.exclusions)]

        hidx, aidx = np.transpose(pair)

        a = calc_angles(
            self.d.positions[hidx],
            self.h.positions[hidx],
            self.a.positions[aidx],
            box=box,
        )
        idx2 = np.where(a > self.a_crit)
        hidx = hidx[idx2]
        aidx = aidx[idx2]

        nbonds = len(hidx)  # number of hbonds at t=0
        results = np.zeros_like(
            np.arange(start, stop, self._skip), dtype=np.float32
        )

        if self.time_cut:
            count = np.zeros(nbonds, dtype=np.float64)

        for i, ts in enumerate(self.u.trajectory[start : stop : self._skip]):
            box = self.u.dimensions if self.pbc else None

            d = calc_bonds(
                self.h.positions[hidx], self.a.positions[aidx], box=box
            )
            a = calc_angles(
                self.d.positions[hidx],
                self.h.positions[hidx],
                self.a.positions[aidx],
                box=box,
            )

            winners = (d < self.d_crit) & (a > self.a_crit)
            results[i] = winners.sum()

            if self.bond_type == "continuous":
                hidx = hidx[np.where(winners)]
                aidx = aidx[np.where(winners)]
            elif self.bond_type == "intermittent":
                if self.time_cut:
                    count[~winners] += self._skip * self.u.trajectory.dt
                    count[winners] = 0  # Reset timer for winners

                    hidx = hidx[count < self.time_cut]
                    aidx = aidx[count < self.time_cut]
                    count = count[count < self.time_cut]
                else:
                    pass

            if len(hidx) == 0:  # Once everyone has lost, the fun stops
                break

        results /= nbonds

        return results

    def solve(self, p_guess=None):
        pass

    def __repr__(self):
        return (
            "<MDAnalysis HydrogenBondAutoCorrel analysis measuring the "
            "{btype} lifetime of {n} different hydrogens>"
            "".format(btype=self.bond_type, n=len(self.h))
        )
