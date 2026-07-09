

import warnings
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass
from typing import ClassVar, Dict, List, Optional, Tuple

import numpy as np

RDBONDORDER = {}
with suppress(ImportError):
    from rdkit import Chem
    from rdkit.Chem.AllChem import AssignBondOrdersFromTemplate
    from rdkit.Chem.rdChemReactions import ChemicalReaction, ReactionFromSmarts

    RDBONDORDER = {
        1: Chem.BondType.SINGLE,
        1.5: Chem.BondType.AROMATIC,
        "ar": Chem.BondType.AROMATIC,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
    }
    RDBONDORDER.update({str(key): value for key, value in RDBONDORDER.items()})
    PERIODIC_TABLE = Chem.GetPeriodicTable()

with suppress(ImportError):
    from rdkit.Chem.rdDetermineBonds import (
        DetermineBondOrders,
    )  # available since 2022.09.1


def reorder_atoms(
    mol: "Chem.Mol", field: str = "_MDAnalysis_index"
) -> "Chem.Mol":
    pass


def sanitize_mol(mol: "Chem.Mol") -> None:
    pass


@dataclass(frozen=True)
class MDAnalysisInferrer:

    MONATOMIC_CATION_CHARGES: ClassVar[Dict[int, int]] = {
        3: 1,
        11: 1,
        19: 1,
        37: 1,
        47: 1,
        55: 1,
        12: 2,
        20: 2,
        29: 2,
        30: 2,
        38: 2,
        56: 2,
        26: 2,  # Fe could also be +3
        13: 3,
    }
    STANDARDIZATION_REACTIONS: ClassVar[List[str]] = [
        "[C-;X2;H0:1]=[O:2]>>[C+0:1]=[O:2]",  # Cterm
        "[N-;X2;H1;$(N-[*^3]):1]>>[N+0:1]",  # Nterm
        "[#6-:1]-[#6:2]=[O:3]>>[#6+0:1]=[#6:2]-[O-:3]",  # keto-enolate
        "[C-;v3:1]-[#7+0;v3;H2:2]>>[#6+0:1]=[#7+:2]",  # ARG
        "[#6+0;H0:1]=[#6+0:2]-[#7;X3:3]-[#6-;X3:4]"
        ">>[#6:1]=[#6:2]-[#7+:3]=[#6+0:4]",  # HIP
        "[S;D4;!v6:1]-[*-:2]>>[S;v6:1]=[*+0:2]",  # sulfone
        "[#7+0;X3:1]-[*-:2]>>[#7+:1]=[*+0:2]",  # charged-N
    ]

    max_iter: int = 200
    sanitize: bool = True

    def __call__(self, mol: "Chem.Mol") -> "Chem.Mol":
        """Infer bond orders and formal charges in the molecule.

        Parameters
        ----------
        mol : Chem.Mol
            The molecule to infer bond orders and charges for.

        Returns
        -------
        A new molecule with proper bond orders and charges.
        """
        self._infer_bo_and_charges(mol)
        mol = self._standardize_patterns(mol)
        mol = reorder_atoms(mol)
        if self.sanitize:
            sanitize_mol(mol)
        return mol

    @classmethod
    def _atom_sorter(cls, atom: "Chem.Atom") -> Tuple[int, int]:
        pass

    @classmethod
    def _infer_bo_and_charges(cls, mol: "Chem.Mol") -> None:
        pass

    @staticmethod
    def _get_nb_unpaired_electrons(atom: "Chem.Atom") -> List[int]:
        pass

    def _standardize_patterns(
        self, mol: "Chem.Mol", max_iter: Optional[int] = None
    ) -> "Chem.Mol":
        pass

    @staticmethod
    def _apply_reactions(
        reactions: List["ChemicalReaction"], reactant: "Chem.Mol"
    ) -> None:
        pass

    def _rebuild_conjugated_bonds(
        self, mol: "Chem.Mol", max_iter: Optional[int] = None
    ) -> None:
        pass


@dataclass(frozen=True)
class TemplateInferrer:

    template: "Chem.Mol"
    adjust_hydrogens: bool = True

    def __call__(self, mol: "Chem.Mol") -> "Chem.Mol":
        if self.adjust_hydrogens:
            return self.assign_from_template_with_adjusted_hydrogens(mol)
        return AssignBondOrdersFromTemplate(self.template, mol)

    def assign_from_template_with_adjusted_hydrogens(
        self, mol: "Chem.Mol", index_field: str = "_MDAnalysis_index"
    ) -> "Chem.Mol":
        pass


@dataclass(frozen=True)
class RDKitInferrer:

    charge: int = 0

    def __call__(self, mol: "Chem.Mol") -> "Chem.Mol":
        new = Chem.Mol(mol)
        DetermineBondOrders(new, charge=self.charge)
        return new
