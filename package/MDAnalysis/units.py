

import warnings


class DeprecatedKeyAccessDict(dict):
    deprecated_kB = "Boltzman_constant"

    def __getitem__(self, key):
        if key == self.deprecated_kB:
            wmsg = (
                "Please use 'Boltzmann_constant' henceforth. The key "
                "'Boltzman_constant' was a typo and will be removed "
                "in MDAnalysis 2.8.0."
            )
            warnings.warn(wmsg, DeprecationWarning)
            key = "Boltzmann_constant"
        return super().__getitem__(key)



constants = DeprecatedKeyAccessDict(
    {
        "N_Avogadro": 6.02214129e23,  # mol**-1
        "elementary_charge": 1.602176565e-19,  # As
        "calorie": 4.184,  # J
        "Boltzmann_constant": 8.314462159e-3,  # KJ (mol K)**-1
        "electric_constant": 5.526350e-3,  # As (Angstroms Volts)**-1
    }
)

lengthUnit_factor = {
    "Angstrom": 1.0,
    "A": 1.0,
    "angstrom": 1.0,
    "\u212b": 1.0,  # Unicode and UTF-8 encoded symbol for angstroms
    "nm": 1.0 / 10,
    "nanometer": 1.0 / 10,
    "pm": 1e2,
    "picometer": 1e2,
    "fm": 1e5,
    "femtometer": 1e5,
}


water = {
    "exp": 0.997,
    "SPC": 0.985,
    "TIP3P": 1.002,
    "TIP4P": 1.001,  # in g cm**-3
    "MolarMass": 18.016,  # in g mol**-1
}

densityUnit_factor = {
    "Angstrom^{-3}": 1 / 1.0,
    "A^{-3}": 1 / 1.0,
    "\u212b^{-3}": 1 / 1.0,
    "nm^{-3}": 1 / 1e-3,
    "nanometer^{-3}": 1 / 1e-3,
    "Molar": 1 / (1e-27 * constants["N_Avogadro"]),
    "SPC": 1
    / (1e-24 * constants["N_Avogadro"] * water["SPC"] / water["MolarMass"]),
    "TIP3P": 1
    / (1e-24 * constants["N_Avogadro"] * water["TIP3P"] / water["MolarMass"]),
    "TIP4P": 1
    / (1e-24 * constants["N_Avogadro"] * water["TIP4P"] / water["MolarMass"]),
    "water": 1
    / (1e-24 * constants["N_Avogadro"] * water["exp"] / water["MolarMass"]),
}


timeUnit_factor = {
    "ps": 1.0,
    "picosecond": 1.0,  # 1/1.0
    "fs": 1e3,
    "femtosecond": 1e3,  # 1/1e-3,
    "ns": 1e-3,
    "nanosecond": 1e-3,  # 1/1e3,
    "ms": 1e-9,
    "millisecond": 1e-9,  # 1/1e9,
    "us": 1e-6,
    "microsecond": 1e-6,
    "\u03BCs": 1e-6,  # 1/1e6,
    "second": 1e-12,
    "sec": 1e-12,
    "s": 1e-12,  # 1/1e12,
    "AKMA": 1 / 4.888821e-2,
}

speedUnit_factor = {
    "Angstrom/ps": 1.0,
    "A/ps": 1.0,
    "\u212b/ps": 1.0,
    "Angstrom/picosecond": 1.0,
    "angstrom/picosecond": 1.0,  # 1
    "Angstrom/fs": 1.0 * 1e-3,
    "Angstrom/femtosecond": 1.0 * 1e-3,
    "angstrom/femtosecond": 1.0 * 1e-3,
    "angstrom/fs": 1.0 * 1e-3,
    "A/fs": 1.0 * 1e-3,
    "\u212b/fs": 1.0 * 1e-3,
    "Angstrom/ns": 1.0 * 1e3,
    "A/ns": 1.0 * 1e3,
    "\u212b/ns": 1.0 * 1e3,
    "Angstrom/nanosecond": 1.0 * 1e3,
    "angstrom/nanosecond": 1.0 * 1e3,
    "Angstrom/us": 1.0 * 1e6,
    "angstrom/us": 1.0 * 1e6,
    "A/us": 1.0 * 1e6,
    "A/\u03BCs": 1.0 * 1e6,
    "\u212b/\u03BCs": 1.0 * 1e6,
    "Angstrom/microsecond": 1.0 * 1e6,
    "angstrom/microsecond": 1.0 * 1e6,
    "Angstrom/\u03BCs": 1.0 * 1e6,
    "angstrom/\u03BCs": 1.0 * 1e6,
    "Angstrom/ms": 1.0 * 1e9,
    "Angstrom/millisecond": 1.0 * 1e9,
    "angstrom/millisecond": 1.0 * 1e9,
    "angstrom/ms": 1.0 * 1e9,
    "A/ms": 1.0 * 1e9,
    "\u212b/ms": 1.0 * 1e9,
    "Angstrom/AKMA": 4.888821e-2,
    "A/AKMA": 4.888821e-2,
    "nm/ps": 0.1,
    "nanometer/ps": 0.1,
    "nanometer/picosecond": 0.1,  # 1/10
    "nm/ns": 0.1 / 1e-3,
    "pm/ps": 1e2,
    "m/s": 1e-10 / 1e-12,
}

energyUnit_factor = {
    "kJ/mol": 1.0,
    "kcal/mol": 1 / constants["calorie"],
    "J": 1e3 / constants["N_Avogadro"],
    "eV": 1e3 / (constants["N_Avogadro"] * constants["elementary_charge"]),
}

forceUnit_factor = {
    "kJ/(mol*Angstrom)": 1.0,
    "kJ/(mol*A)": 1.0,
    "kJ/(mol*\u212b)": 1.0,
    "kJ/(mol*nm)": 10.0,
    "Newton": 1e13 / constants["N_Avogadro"],
    "N": 1e13 / constants["N_Avogadro"],
    "J/m": 1e13 / constants["N_Avogadro"],
    "kcal/(mol*Angstrom)": 1 / constants["calorie"],
}

chargeUnit_factor = {
    "e": 1.0,
    "Amber": 18.2223,  # https://ambermd.org/FileFormats.php#parm.dat
    "C": constants["elementary_charge"],
    "As": constants["elementary_charge"],
}

conversion_factor = {
    "length": lengthUnit_factor,
    "density": densityUnit_factor,
    "time": timeUnit_factor,
    "charge": chargeUnit_factor,
    "speed": speedUnit_factor,
    "force": forceUnit_factor,
    "energy": energyUnit_factor,
}

unit_types = {}
for utype, ufactor in conversion_factor.items():
    for unit in ufactor.keys():
        assert not unit in unit_types  # see comment!
        unit_types[unit] = utype

MDANALYSIS_BASE_UNITS = {
    "length": "A",
    "time": "ps",
    "energy": "kJ/mol",
    "charge": "e",
    "force": "kJ/(mol*A)",
    "speed": "A/ps",
}


def get_conversion_factor(unit_type, u1, u2):
    """generate the conversion factor u1 -> u2 by using the base unit as an intermediate

    f[u1 -> u2] = factor[u2]/factor[u1]

    Conversion of :math:`X` (in u1) to :math:`X'` (in u2):

    :math:`X'` = conversion_factor * :math:`X`
    """
    return conversion_factor[unit_type][u2] / conversion_factor[unit_type][u1]


def convert(x, u1, u2):
    """Convert value *x* in unit *u1* to new value in *u2*.

    Returns
    -------
    float
        Converted value.

    Raises
    ------
    ValueError
        The units are not known or if one attempts to convert between
        incompatible units.
    """
    try:
        ut1 = unit_types[u1]
    except KeyError:
        errmsg = (
            f"unit '{u1}' not recognized.\n"
            f"It must be one of {', '.join(unit_types)}."
        )
        raise ValueError(errmsg) from None

    try:
        ut2 = unit_types[u2]
    except KeyError:
        errmsg = (
            f"unit '{u2}' not recognized.\n"
            f"It must be one of {', '.join(unit_types)}."
        )
        raise ValueError(errmsg) from None
    if ut1 != ut2:
        raise ValueError(
            "Cannot convert between unit types " "{0} --> {1}".format(u1, u2)
        )
    return x * get_conversion_factor(ut1, u1, u2)
