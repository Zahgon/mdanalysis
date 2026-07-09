

import os.path

from .. import _SELECTION_WRITERS

from . import base
from . import vmd
from . import pymol
from . import gromacs
from . import charmm
from . import jmol


def get_writer(filename: str, defaultformat: str) -> base.SelectionWriterBase:
    pass
