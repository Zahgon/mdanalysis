

__all__ = [
    "Rama_ref",
    "Janin_ref",
]


from importlib import resources

_base_ref = resources.files("MDAnalysis.analysis.data")
Rama_ref = (_base_ref / "rama_ref_data.npy").as_posix()
Janin_ref = (_base_ref / "janin_ref_data.npy").as_posix()

del resources
