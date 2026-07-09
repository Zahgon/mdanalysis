import inspect
import itertools
import logging
import warnings
from functools import partial
from typing import Iterable, Union

import numpy as np
from .. import coordinates
from ..core.groups import AtomGroup
from ..lib.log import ProgressBar

from .backends import (
    BackendDask,
    BackendMultiprocessing,
    BackendSerial,
    BackendBase,
)
from .results import Results, ResultsGroup

logger = logging.getLogger(__name__)


class AnalysisBase(object):

    @classmethod
    def get_supported_backends(cls):
        """Tuple with backends supported by the core library for a given class.
        User can pass either one of these values as ``backend=...`` to
        :meth:`run()` method, or a custom object that has ``apply`` method
        (see documentation for :meth:`run()`):

         - 'serial': no parallelization
         - 'multiprocessing': parallelization using `multiprocessing.Pool`
         - 'dask': parallelization using `dask.delayed.compute()`. Requires
           installation of `mdanalysis[dask]`

        If you want to add your own backend to an existing class, pass a
        :class:`backends.BackendBase` subclass (see its documentation to learn
        how to implement it properly), and specify ``unsupported_backend=True``.

        Returns
        -------
        tuple
            names of built-in backends that can be used in :meth:`run(backend=...)`


        .. versionadded:: 2.8.0
        """
        return ("serial",)

    _analysis_algorithm_is_parallelizable = False

    @property
    def parallelizable(self):
        pass

    def __init__(self, trajectory, verbose=False, **kwargs):
        self._trajectory = trajectory
        self._verbose = verbose
        self.results = Results()

    def _define_run_frames(
        self, trajectory, start=None, stop=None, step=None, frames=None
    ) -> Union[slice, np.ndarray]:
        """Defines limits for the whole run, as passed by self.run() arguments

        Parameters
        ----------
        trajectory : mda.Reader
            a trajectory Reader
        start : int, optional
            start frame of analysis, by default None
        stop : int, optional
            stop frame of analysis, by default None
        step : int, optional
            number of frames to skip between each analysed frame, by default None
        frames : array_like, optional
            array of integers or booleans to slice trajectory; cannot be
            combined with ``start``, ``stop``, ``step``; by default None

        Returns
        -------
        Union[slice, np.ndarray]
            Appropriate slicer for the trajectory that would give correct iteraction
            order via trajectory[slicer]

        Raises
        ------
        ValueError
            if *both* `frames` and at least one of ``start``, ``stop``, or ``step``
            is provided (i.e. set to not ``None`` value).


        .. versionadded:: 2.8.0
        """
        self._trajectory = trajectory
        if frames is not None:
            if not all(opt is None for opt in [start, stop, step]):
                raise ValueError(
                    "start/stop/step cannot be combined with frames"
                )
            slicer = frames
        else:
            start, stop, step = trajectory.check_slice_indices(
                start, stop, step
            )
            slicer = slice(start, stop, step)
        self.start, self.stop, self.step = start, stop, step
        return slicer

    def _prepare_sliced_trajectory(self, slicer: Union[slice, np.ndarray]):
        """Prepares sliced trajectory for use in subsequent parallel computations:
        namely, assigns self._sliced_trajectory and its appropriate attributes,
        self.n_frames, self.frames and self.times.

        Parameters
        ----------
        slicer : Union[slice, np.ndarray]
            appropriate slicer for the trajectory


        .. versionadded:: 2.8.0
        """
        self._sliced_trajectory = self._trajectory[slicer]
        self.n_frames = len(self._sliced_trajectory)
        self.frames = np.zeros(self.n_frames, dtype=int)
        self.times = np.zeros(self.n_frames)

    def _setup_frames(
        self, trajectory, start=None, stop=None, step=None, frames=None
    ):
        """Pass a Reader object and define the desired iteration pattern
        through the trajectory

        Parameters
        ----------
        trajectory : mda.Reader
            A trajectory Reader
        start : int, optional
            start frame of analysis
        stop : int, optional
            stop frame of analysis
        step : int, optional
            number of frames to skip between each analysed frame
        frames : array_like, optional
            array of integers or booleans to slice trajectory; cannot be
            combined with ``start``, ``stop``, ``step``

            .. versionadded:: 2.2.0

        Raises
        ------
        ValueError
            if *both* `frames` and at least one of ``start``, ``stop``, or
            ``frames`` is provided (i.e., set to another value than ``None``)


        .. versionchanged:: 1.0.0
            Added .frames and .times arrays as attributes

        .. versionchanged:: 2.2.0
            Added ability to iterate through trajectory by passing a list of
            frame indices in the `frames` keyword argument

        .. versionchanged:: 2.8.0
            Split function into two: :meth:`_define_run_frames` and
            :meth:`_prepare_sliced_trajectory`: first one defines the limits
            for the whole run and is executed once during :meth:`run` in
            :meth:`_setup_frames`, second one prepares sliced trajectory for
            each of the workers and gets executed twice: one time in
            :meth:`_setup_frames` for the whole trajectory, second time in
            :meth:`_compute` for each of the computation groups.
        """
        slicer = self._define_run_frames(trajectory, start, stop, step, frames)
        self._prepare_sliced_trajectory(slicer)

    def _single_frame(self):
        """Calculate data from a single frame of trajectory

        Don't worry about normalising, just deal with a single frame.
        Attributes accessible during your calculations:

          - ``self._frame_index``: index of the frame in results array
          - ``self._ts`` -- Timestep instance
          - ``self._sliced_trajectory`` -- trajectory that you're iterating over
          - ``self.results`` -- :class:`MDAnalysis.analysis.results.Results` instance
            holding run results initialized in :meth:`_prepare`.
        """
        raise NotImplementedError("Only implemented in child classes")

    def _prepare(self):
        """
        Set things up before the analysis loop begins.

        Notes
        -----
        ``self.results`` is initialized already in :meth:`self.__init__` with an
        empty instance of :class:`MDAnalysis.analysis.results.Results` object.
        You can still call your attributes as if they were usual ones,
        ``Results`` just keeps track of that to be able to run a proper
        aggregation after a parallel run, if necessary.
        """
        pass  # pylint: disable=unnecessary-pass

    def _conclude(self):
        """Finalize the results you've gathered.

        Called at the end of the :meth:`run` method to finish everything up.

        Notes
        -----
        Aggregation of results from individual workers happens in
        :meth:`self.run()`, so here you have to implement everything as if you
        had a non-parallel run. If you want to enable proper aggregation for
        parallel runs for you analysis class, implement ``self._get_aggregator``
        and check :mod:`MDAnalysis.analysis.results` for how to use it.
        """
        pass  # pylint: disable=unnecessary-pass

    def _compute(
        self,
        indexed_frames: np.ndarray,
        verbose: bool = None,
        *,
        progressbar_kwargs=None,
    ) -> "AnalysisBase":
        pass

    def _setup_computation_groups(
        self,
        n_parts: int,
        start: int = None,
        stop: int = None,
        step: int = None,
        frames: Union[slice, np.ndarray] = None,
    ) -> list[np.ndarray]:
        """
        Splits the trajectory frames, defined by ``start/stop/step`` or
        ``frames``, into ``n_parts`` even groups, preserving their indices.

        Parameters
        ----------
        n_parts : int
            number of parts to split the workload into
        start : int, optional
            start frame
        stop : int, optional
            stop frame
        step : int, optional
            step size for analysis (1 means to read every frame)
        frames : array_like, optional
            array of integers or booleans to slice trajectory; ``frames`` can
            only be used *instead* of ``start``, ``stop``, and ``step``. Setting
            *both* ``frames`` and at least one of ``start``, ``stop``, ``step``
            to a non-default value will raise a :exc:`ValueError`.

        Raises
        ------
        ValueError
            if *both* ``frames`` and at least one of ``start``, ``stop``, or
            ``frames`` is provided (i.e., set to another value than ``None``)

        Returns
        -------
        computation_groups : list[np.ndarray]
            list of (n, 2) shaped np.ndarrays with frame indices and numbers


        .. versionadded:: 2.8.0
        """
        if frames is None:
            start, stop, step = self._trajectory.check_slice_indices(
                start, stop, step
            )
            used_frames = np.arange(start, stop, step)
        elif not all(opt is None for opt in [start, stop, step]):
            raise ValueError("start/stop/step cannot be combined with frames")
        else:
            used_frames = frames

        if all(isinstance(obj, bool) for obj in used_frames):
            arange = np.arange(len(used_frames))
            used_frames = arange[used_frames]

        enumerated_frames = np.vstack(
            [np.arange(len(used_frames)), used_frames]
        ).T
        if len(enumerated_frames) == 0:
            return [np.empty((0, 2), dtype=np.int64)]
        elif len(enumerated_frames) < n_parts:
            n_parts = len(enumerated_frames)
            warnings.warn(
                f"Set `n_parts` to {n_parts} to match the total "
                "number of frames being analyzed"
            )

        return np.array_split(enumerated_frames, n_parts)

    def _configure_backend(
        self,
        backend: Union[str, BackendBase],
        n_workers: int,
        unsupported_backend: bool = False,
    ) -> BackendBase:
        """Matches a passed backend string value with class attributes
        :attr:`parallelizable` and :meth:`get_supported_backends()`
        to check if downstream calculations can be performed.

        Parameters
        ----------
        backend : Union[str, BackendBase]
            backend to be used:
               - ``str`` is matched to a builtin backend (one of "serial",
                 "multiprocessing" and "dask")
               - ``BackendBase`` subclass is checked for the presence of
                 an :meth:`apply` method
        n_workers : int
            positive integer with number of workers (processes, in case of
            built-in backends) to split the work between
        unsupported_backend : bool, optional
            if you want to run your custom backend on a parallelizable class
            that has not been tested by developers, by default ``False``

        Returns
        -------
        BackendBase
            instance of a ``BackendBase`` class that will be used for computations

        Raises
        ------
        ValueError
            if :attr:`parallelizable` is set to ``False`` but backend is
            not ``serial``
        ValueError
            if :attr:`parallelizable` is ``True`` and custom backend instance is used
            without specifying ``unsupported_backend=True``
        ValueError
            if your trajectory has associated parallelizable transformations
            but backend is not serial
        ValueError
            if ``n_workers`` was specified twice -- in the run() method and durin
            ``__init__`` of a custom backend
        ValueError
            if your backend object instance doesn't have an ``apply`` method


        .. versionadded:: 2.8.0
        """
        builtin_backends = {
            "serial": BackendSerial,
            "multiprocessing": BackendMultiprocessing,
            "dask": BackendDask,
        }

        backend_class = builtin_backends.get(backend, backend)
        supported_backend_classes = [
            builtin_backends.get(b) for b in self.get_supported_backends()
        ]

        if not self.parallelizable and backend_class is not BackendSerial:
            raise ValueError(f"Can not parallelize class {self.__class__}")

        if (
            not unsupported_backend
            and self.parallelizable
            and backend_class not in supported_backend_classes
        ):
            raise ValueError(
                (
                    f"Must specify 'unsupported_backend=True'"
                    f"if you want to use a custom {backend_class=} for {self.__class__}"
                )
            )

        if backend_class is not BackendSerial and any(
            not t.parallelizable for t in self._trajectory.transformations
        ):
            raise ValueError(
                (
                    "Trajectory should not have "
                    "associated unparallelizable transformations"
                )
            )

        if isinstance(backend, str):
            return backend_class(n_workers=n_workers)

        if (
            isinstance(backend, BackendBase)
            and n_workers is not None
            and hasattr(backend, "n_workers")
            and backend.n_workers != n_workers
        ):
            raise ValueError(
                (
                    f"n_workers specified twice: in {backend.n_workers=}"
                    f"and in run({n_workers=}). Remove it from run()"
                )
            )

        if not isinstance(backend, BackendBase) or not hasattr(
            backend, "apply"
        ):
            raise ValueError(
                (
                    f"{backend=} is invalid: should have 'apply' method "
                    "and be instance of MDAnalysis.analysis.backends.BackendBase"
                )
            )
        return backend

    def run(
        self,
        start: int = None,
        stop: int = None,
        step: int = None,
        frames: Iterable = None,
        verbose: bool = None,
        n_workers: int = None,
        n_parts: int = None,
        backend: Union[str, BackendBase] = None,
        *,
        unsupported_backend: bool = False,
        progressbar_kwargs=None,
    ):
        """Perform the calculation

        Parameters
        ----------
        start : int, optional
            start frame of analysis
        stop : int, optional
            stop frame of analysis
        step : int, optional
            number of frames to skip between each analysed frame
        frames : array_like, optional
            array of integers or booleans to slice trajectory; ``frames`` can
            only be used *instead* of ``start``, ``stop``, and ``step``. Setting
            *both* ``frames`` and at least one of ``start``, ``stop``, ``step``
            to a non-default value will raise a :exc:`ValueError`.

            .. versionadded:: 2.2.0
        verbose : bool, optional
            Turn on verbosity

        progressbar_kwargs : dict, optional
            ProgressBar keywords with custom parameters regarding progress bar
            position, etc; see :class:`MDAnalysis.lib.log.ProgressBar`
            for full list. Available only for ``backend='serial'``
        backend : Union[str, BackendBase], optional
            By default, performs calculations in a serial fashion.
            Otherwise, user can choose a backend: ``str`` is matched to a
            builtin backend (one of ``serial``, ``multiprocessing`` and
            ``dask``), or a :class:`MDAnalysis.analysis.results.BackendBase`
            subclass.

            .. versionadded:: 2.8.0
        n_workers : int
            positive integer with number of workers (processes, in case of
            built-in backends) to split the work between

            .. versionadded:: 2.8.0
        n_parts : int, optional
            number of parts to split computations across. Can be more than
            number of workers.

            .. versionadded:: 2.8.0
        unsupported_backend : bool, optional
            if you want to run your custom backend on a parallelizable class
            that has not been tested by developers, by default False

            .. versionadded:: 2.8.0


        .. versionchanged:: 2.2.0
            Added ability to analyze arbitrary frames by passing a list of
            frame indices in the `frames` keyword argument.

        .. versionchanged:: 2.5.0
            Add `progressbar_kwargs` parameter,
            allowing to modify description, position etc of tqdm progressbars

        .. versionchanged:: 2.8.0
            Introduced ``backend``, ``n_workers``, ``n_parts`` and
            ``unsupported_backend`` keywords, and refactored the method logic to
            support parallelizable execution.
        """
        backend = "serial" if backend is None else backend

        progressbar_kwargs = (
            {} if progressbar_kwargs is None else progressbar_kwargs
        )
        if (progressbar_kwargs or verbose) and not (
            backend == "serial" or isinstance(backend, BackendSerial)
        ):
            raise ValueError(
                "Can not display progressbar with non-serial backend"
            )

        if n_workers is None:
            n_workers = (
                backend.n_workers
                if isinstance(backend, BackendBase)
                and hasattr(backend, "n_workers")
                else 1
            )

        n_parts = n_workers if n_parts is None else n_parts

        executor = self._configure_backend(
            backend=backend,
            n_workers=n_workers,
            unsupported_backend=unsupported_backend,
        )
        if (
            hasattr(executor, "n_workers") and n_parts < executor.n_workers
        ):  # using executor's value here for non-default executors
            warnings.warn(
                (
                    f"Analysis not making use of all workers: "
                    f"{executor.n_workers=} is greater than {n_parts=}"
                )
            )

        worker_func = partial(
            self._compute,
            progressbar_kwargs=progressbar_kwargs,
            verbose=verbose,
        )
        self._setup_frames(
            trajectory=self._trajectory,
            start=start,
            stop=stop,
            step=step,
            frames=frames,
        )
        computation_groups = self._setup_computation_groups(
            start=start, stop=stop, step=step, frames=frames, n_parts=n_parts
        )

        remote_objects: list["AnalysisBase"] = executor.apply(
            worker_func, computation_groups
        )
        self.frames = np.hstack([obj.frames for obj in remote_objects])
        self.times = np.hstack([obj.times for obj in remote_objects])

        remote_results = [obj.results for obj in remote_objects]
        results_aggregator = self._get_aggregator()
        self.results = results_aggregator.merge(remote_results)

        self._conclude()
        return self

    def _get_aggregator(self) -> ResultsGroup:
        """Returns a default aggregator that takes entire results
        if there is a single object, and raises ValueError otherwise

        Returns
        -------
        ResultsGroup
            aggregating object


        .. versionadded:: 2.8.0
        """
        return ResultsGroup(lookup=None)


class AnalysisFromFunction(AnalysisBase):

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return ("serial", "multiprocessing", "dask")

    def __init__(self, function, trajectory=None, *args, **kwargs):
        if (trajectory is not None) and (
            not isinstance(trajectory, coordinates.base.ProtoReader)
        ):
            args = (trajectory,) + args
            trajectory = None

        if trajectory is None:
            for arg in itertools.chain(args, kwargs.values()):
                if isinstance(arg, AtomGroup):
                    trajectory = arg.universe.trajectory
                    break

        if trajectory is None:
            raise ValueError("Couldn't find a trajectory")

        self.function = function
        self.args = args

        self.kwargs = kwargs

        super(AnalysisFromFunction, self).__init__(trajectory)


    def _get_aggregator(self):
        return ResultsGroup({"timeseries": ResultsGroup.flatten_sequence})


    def _conclude(self):
        self.results.frames = self.frames
        self.results.times = self.times
        self.results.timeseries = np.asarray(self.results.timeseries)


def analysis_class(function):
    pass


def _filter_baseanalysis_kwargs(function, kwargs):
    pass
