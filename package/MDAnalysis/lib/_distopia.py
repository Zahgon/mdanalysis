
import warnings
from packaging.version import Version

MIN_DISTOPIA_VERSION = Version("0.4.0")

try:
    import distopia
except ImportError:
    HAS_DISTOPIA = False
    distopia_version = Version("0.0.0")
else:
    HAS_DISTOPIA = True

    try:
        distopia_version = Version(distopia.__version__)
    except AttributeError:
        distopia_version = Version("0.0.0")
    if distopia_version < MIN_DISTOPIA_VERSION:
        warnings.warn(
            f"distopia version {distopia_version} is too old; "
            f"need at least {MIN_DISTOPIA_VERSION}, Your installed version of "
            "distopia will NOT be used.",
            category=RuntimeWarning,
        )
        HAS_DISTOPIA = False


import numpy as np


def calc_bond_distance_ortho(
    coords1: np.ndarray,
    coords2: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.distances_ortho(coords1, coords2, box[:3], results=results)


def calc_bond_distance(
    coords1: np.ndarray, coords2: np.ndarray, results: np.ndarray
) -> None:
    distopia.distances_no_box(coords1, coords2, results=results)


def calc_bond_distance_triclinic(
    coords1: np.ndarray,
    coords2: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.distances_triclinic(coords1, coords2, box, results=results)


def calc_angle(
    coords1: np.ndarray,
    coords2: np.ndarray,
    coords3: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.angles_no_box(coords1, coords2, coords3, results=results)


def calc_angle_ortho(
    coords1: np.ndarray,
    coords2: np.ndarray,
    coords3: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.angles_ortho(coords1, coords2, coords3, box[:3], results=results)


def calc_angle_triclinic(
    coords1: np.ndarray,
    coords2: np.ndarray,
    coords3: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:

    distopia.angles_triclinic(coords1, coords2, coords3, box, results=results)


def calc_dihedral(
    coords1: np.ndarray,
    coords2: np.ndarray,
    coords3: np.ndarray,
    coords4: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.dihedrals_no_box(
        coords1, coords2, coords3, coords4, results=results
    )


def calc_dihedral_ortho(
    coords1: np.ndarray,
    coords2: np.ndarray,
    coords3: np.ndarray,
    coords4: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.dihedrals_ortho(
        coords1, coords2, coords3, coords4, box[:3], results=results
    )


def calc_dihedral_triclinic(
    coords1: np.ndarray,
    coords2: np.ndarray,
    coords3: np.ndarray,
    coords4: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.dihedrals_triclinic(
        coords1, coords2, coords3, coords4, box, results=results
    )


def calc_distance_array(
    coords1: np.ndarray, coords2: np.ndarray, results: np.ndarray
) -> None:
    distopia.distance_array_no_box(coords1, coords2, results=results)


def calc_distance_array_ortho(
    coords1: np.ndarray,
    coords2: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.distance_array_ortho(coords1, coords2, box[:3], results=results)


def calc_distance_array_triclinic(
    coords1: np.ndarray,
    coords2: np.ndarray,
    box: np.ndarray,
    results: np.ndarray,
) -> None:
    distopia.distance_array_triclinic(coords1, coords2, box, results=results)


def calc_self_distance_array(coords: np.ndarray, results: np.ndarray) -> None:
    distopia.self_distance_array_no_box(coords, results=results)


def calc_self_distance_array_ortho(
    coords: np.ndarray, box: np.ndarray, results: np.ndarray
) -> None:
    distopia.self_distance_array_ortho(coords, box[:3], results=results)


def calc_self_distance_array_triclinic(
    coords: np.ndarray, box: np.ndarray, results: np.ndarray
) -> None:
    distopia.self_distance_array_triclinic(coords, box, results=results)
