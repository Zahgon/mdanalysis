
__version__ = "0.0.5"


class InactiveDueCreditCollector(object):

    def _donothing(self, *args, **kwargs):
        """Perform no good and no bad"""
        pass  # pylint: disable=unnecessary-pass

    def dcite(self, *args, **kwargs):
        """If I could cite I would"""


        return nondecorating_decorator

    cite = load = add = _donothing

    def __repr__(self):
        return self.__class__.__name__ + "()"


def _donothing_func(*args, **kwargs):
    """Perform no good and no bad"""
    pass  # pylint: disable=unnecessary-pass


try:
    import sys
    import os
    import duecredit

    from duecredit import due, BibTeX, Doi, Url

    if "due" in locals() and not hasattr(due, "cite"):
        raise RuntimeError(
            "Imported due lacks .cite. DueCredit is now disabled"
        )
except Exception as err:
    if not isinstance(err, ImportError):
        import logging
        import warnings

        errmsg = "Failed to import duecredit due to {}".format(str(err))
        warnings.warn(errmsg)
        logging.getLogger("duecredit").error(
            "Failed to import duecredit due to {}".format(str(err))
        )

    due = InactiveDueCreditCollector()
    BibTeX = Doi = Url = _donothing_func

