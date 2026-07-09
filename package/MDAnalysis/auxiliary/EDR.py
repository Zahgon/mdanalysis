
from pathlib import Path
import warnings
from typing import Optional, Union, Dict, List

import numpy as np

from . import base
from .. import units

try:
    import pyedr
except ImportError:
    HAS_PYEDR = False
else:
    HAS_PYEDR = True


class EDRStep(base.AuxStep):

    def __init__(
        self,
        time_selector: str = "Time",
        data_selector: Optional[str] = None,
        **kwargs,
    ):
        super(EDRStep, self).__init__(
            time_selector=time_selector, data_selector=data_selector, **kwargs
        )

    def _select_time(self, key: str) -> np.float64:
        pass



class EDRReader(base.AuxReader):

    format = "EDR"
    _Auxstep = EDRStep

    def __init__(self, filename: str, convert_units: bool = True, **kwargs):
        if not HAS_PYEDR:
            raise ImportError(
                "EDRReader: To read EDR files please install " "pyedr."
            )
        self._auxdata = Path(filename).resolve()
        self.data_dict = pyedr.edr_to_dict(filename)
        self.unit_dict = pyedr.get_unit_dictionary(filename)
        self.convert_units = convert_units
        if self.convert_units:
            self._convert_units()
        self._n_steps = len(self.data_dict["Time"])
        self.terms = list(self.data_dict.keys())
        super(EDRReader, self).__init__(**kwargs)

    def _convert_units(self):
        """Called during :func:`__init__` to convert the units found in the EDR
        file to MDAnalysis base units"""
        unknown_units = []
        for term, unit in self.unit_dict.items():
            try:
                unit_type = units.unit_types[unit]
            except KeyError:
                if unit not in unknown_units:
                    unknown_units.append(unit)
                continue  # skip conversion if unit not defined yet

            target_unit = units.MDANALYSIS_BASE_UNITS[unit_type]
            data = self.data_dict[term]
            self.data_dict[term] = units.convert(data, unit, target_unit)
            self.unit_dict[term] = units.MDANALYSIS_BASE_UNITS[unit_type]
        if unknown_units:
            warnings.warn(
                "Could not find unit type for the following "
                f"units: {unknown_units}"
            )

    def _memory_usage(self):
        size = 0
        for array in self.data_dict.values():
            size += array.nbytes
        return size

    def _read_next_step(self) -> EDRStep:
        """Read next auxiliary step and update ``auxstep``.

        Returns
        -------
        AuxStep object
            Updated with the data for the new step.

        Raises
        ------
        StopIteration
            When end of auxiliary data set is reached.
        """
        auxstep = self.auxstep
        new_step = self.step + 1
        if new_step < self.n_steps:
            auxstep._data = {
                term: self.data_dict[term][self.step + 1]
                for term in self.terms
            }
            auxstep.step = new_step
            return auxstep
        else:
            self.rewind()
            if self.n_steps > 1:
                raise StopIteration

    def _go_to_step(self, i: int) -> EDRStep:
        """Move to and read i-th auxiliary step.

        Parameters
        ----------
        i: int
            Step number (0-indexed) to move to

        Returns
        -------
        :class:`EDRStep`

        Raises
        ------
        ValueError
            If step index not in valid range.
        """
        if i >= self.n_steps or i < 0:
            raise ValueError(
                "Step index {0} is not valid for auxiliary "
                "(num. steps {1})".format(i, self.n_steps)
            )
        self.auxstep.step = i - 1
        self.next()
        return self.auxstep

    def read_all_times(self) -> np.ndarray:
        """Get list of time at each step.

        Returns
        -------
        NumPy array of float
            Time at each step.
        """
        return self.data_dict[self.time_selector]

    def get_data(
        self, data_selector: Union[str, List[str], None] = None
    ) -> Dict[str, np.ndarray]:
        pass
