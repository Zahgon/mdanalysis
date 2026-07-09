

__all__ = ["Universe", "Writer", "AtomGroup", "ResidueGroup", "SegmentGroup"]

import logging
import warnings
from typing import Dict


logger = logging.getLogger("MDAnalysis.__init__")

from .version import __version__

try:
    from .authors import __authors__
except ImportError:
    logger.info("Could not find authors.py, __authors__ will be empty.")
    __authors__ = []

_READERS: Dict = {}
_READER_HINTS: Dict = {}
_SINGLEFRAME_WRITERS: Dict = {}
_MULTIFRAME_WRITERS: Dict = {}
_PARSERS: Dict = {}
_PARSER_HINTS: Dict = {}
_SELECTION_WRITERS: Dict = {}
_CONVERTERS: Dict = {}
_TOPOLOGY_ATTRS: Dict = {}  # {attrname: cls}
_TOPOLOGY_TRANSPLANTS: Dict = (
    {}
)  # {name: [attrname, method, transplant class]}
_TOPOLOGY_ATTRNAMES: Dict = {}  # {lower case name w/o _ : name}
_GUESSERS: Dict = {}

from .exceptions import (
    SelectionError,
    NoDataError,
    ApplicationError,
    SelectionWarning,
    MissingDataWarning,
    ConversionWarning,
    FileFormatWarning,
    StreamWarning,
)

from .lib import log
from .lib.log import start_logging, stop_logging

logging.getLogger("MDAnalysis").addHandler(log.NullHandler())
del logging

warnings.filterwarnings(
    action="once", category=DeprecationWarning, module="MDAnalysis"
)


from . import units

from .core.universe import Universe, Merge
from .core.groups import AtomGroup, ResidueGroup, SegmentGroup
from .coordinates.core import writer as Writer

from . import converters

from .due import due, Doi, BibTeX

due.cite(
    Doi("10.25080/majora-629e541a-00e"),
    description="Molecular simulation analysis library",
    path="MDAnalysis",
    cite_module=True,
)
due.cite(
    Doi("10.1002/jcc.21787"),
    description="Molecular simulation analysis library",
    path="MDAnalysis",
    cite_module=True,
)

del Doi, BibTeX
