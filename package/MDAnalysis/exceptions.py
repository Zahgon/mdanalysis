


class SelectionError(Exception):
    pass


class NoDataError(ValueError, AttributeError):
    pass


class ApplicationError(OSError):
    pass


class SelectionWarning(Warning):
    pass


class MissingDataWarning(Warning):
    pass


class ConversionWarning(Warning):
    pass


class FileFormatWarning(Warning):
    pass


class StreamWarning(Warning):
    pass


class DuplicateWarning(UserWarning):
    pass
