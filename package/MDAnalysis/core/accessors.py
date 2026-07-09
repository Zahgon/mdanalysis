

from functools import partial, update_wrapper

from .. import _CONVERTERS


class Accessor:

    def __init__(self, name, accessor):
        self._accessor = accessor
        self._name = name

    def __get__(self, obj, cls):
        if obj is None:
            return self._accessor
        wrapped = self._accessor(obj)
        object.__setattr__(obj, self._name, wrapped)
        return wrapped


class ConverterWrapper:

    _CONVERTERS = {}

    def __init__(self, ag):
        """
        Parameters
        ----------
        ag : AtomGroup
            The AtomGroup to convert
        """
        self._ag = ag
        for lib, converter_cls in _CONVERTERS.items():
            method_name = lib.lower()
            try:
                converter = self._CONVERTERS[method_name]
            except KeyError:
                converter = converter_cls().convert
                self._CONVERTERS[method_name] = converter
            convert = partial(converter, self._ag)
            update_wrapper(convert, converter)
            setattr(self, method_name, convert)

    def __call__(self, package, *args, **kwargs):
        try:
            convert = getattr(self, package.lower())
        except AttributeError:
            raise ValueError(
                f"No {package!r} converter found. Available: "
                f"{' '.join(self._CONVERTERS.keys())}"
            ) from None
        return convert(*args, **kwargs)
