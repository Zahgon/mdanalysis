

from .. import _CONVERTERS
from ..coordinates.base import IOBase
from ..lib.util import asiterable


class _Convertermeta(type):
    def __init__(cls, name, bases, classdict):
        type.__init__(type, name, bases, classdict)
        try:
            fmt = asiterable(classdict["lib"])
        except KeyError:
            pass
        else:
            for f in fmt:
                f = f.upper()
                _CONVERTERS[f] = cls


class ConverterBase(IOBase, metaclass=_Convertermeta):

    def __repr__(self):
        return "<{cls}>".format(cls=self.__class__.__name__)

    def convert(self, obj):
        raise NotImplementedError
