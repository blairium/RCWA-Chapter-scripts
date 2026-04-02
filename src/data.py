<<<<<<< HEAD
from periodictable.density import density
from periodictable.xsf import index_of_refraction
import pathlib
import functools
import numpy as np
from periodictable import core, elements, formulas
from rich.pretty import pprint
from scipy.constants import Avogadro
import math

script_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
data_path = script_dir / "mcn_mat_list.txt"


materials: dict[str, core.Element | formulas.Formula] = dict()
with open(data_path, "r") as f:
    for line in f:
        val = line.strip()
        if core.iselement(val):
            materials[val] = elements.symbol(line.strip())
        else:
            materials[val] = formulas.parse_formula(line.strip())

# for key, value in materials.items():
#     if value.density:
#         pass
#     else:
#         materials[key] = formulas.parse_formula(f'{key}@{value}')
#         print(key, value.density)
densities: dict[str, float] = {
    "Al2O3": 3.97,  # https://chemicalsafety.ilo.org/dyn/icsc/showcard.display?p_card_id=0351
    "NiCr": 8.3,  # https://bgh.de/media/b7/e3/e4/1710317240/24869_BGH_en_US.pdf
    "SiO2": 2.2,  # Crystalline silica https://pubchem.ncbi.nlm.nih.gov/source/hsdb/7168
    "TiO2": 4.17,  # https://pubchem.ncbi.nlm.nih.gov/source/hsdb/869
    "ITO": 7.14,  # https://mds.umicore.com/storage/eom/tfp/4.pdf
    "Ta2O5": 8.2,  # https://www.lesker.com/newweb/deposition_materials/depositionmaterials_evaporationmaterials_1.cfm?pgid=ta4
    "Nb2O5": 4.6,  # https://www.lesker.com/newweb/deposition_materials/depositionmaterials_evaporationmaterials_1.cfm?pgid=Nb2O5
    "NiFe": 8.2,  # approx https://www.kanthal.com/en/knowledge-hub/heating-material-knowledge/resistance-alloys-for-lower-temperature-applications2/nickel-iron-alloys/
    "Y2O3": 5.01,  # https://www.lesker.com/newweb/deposition_materials/depositionmaterials_evaporationmaterials_1.cfm?pgid=yo1
    "C5H8O2": 1.18,  # PMMA https://www.chemicalbook.com/ChemicalProductProperty_EN_CB1221699.htm
    "HSiO": 1.84,  # HSQ https://iopscience-iop-org.ez.library.latrobe.edu.au/article/10.1143/JJAP.18.1931/pdf,
    "Si3N4": 3.18,  # https://www.steeldata.info/semi/demo/help/compounds/120.html
}

for key, value in densities.items():
    materials[key] = formulas.parse_formula(f"{key}@{value}")


def find_nearest(array, value):
    idx = np.searchsorted(array, value, side="left")
    if idx > 0 and (
        idx == len(array)
        or math.fabs(value - array[idx - 1]) < math.fabs(value - array[idx])
    ):
        return array[idx - 1]
    else:
        return array[idx]


@functools.lru_cache
def get_optical_constants(
    compound: str, wavelength: float, density: str | None = None
) -> complex:
    """
    Get the complex refractive index of a compound at a given wavelength.

    Args:
        compound (str): The compound name (e.g., "Ni").
        wavelength (float): The wavelength in nm.

    Returns
    -------
        complex: The complex refractive index.
    """
    compound = str(compound)
    if compound.upper() == "PMMA":
        compound = "C5H8O2"
    if compound in materials.keys():
        density = materials[compound].density

    wavelength_angstrom = wavelength * 1e1  # Convert to Angstrom
    nk = index_of_refraction(compound, density=density, wavelength=wavelength_angstrom)
    return nk.real + abs(nk.imag) * 1j


if __name__ == "__main__":
    import matplotlib

    print(matplotlib.matplotlib_fname())
    # print((formulas.parse_formula("HSiO").molecular_mass / Avogadro) / (7e-24))
    # print(Avogadro)
    # with open("output.txt", "a") as f:
    #     for mat in materials.keys():
    #         string = f"{r'\ce{'}{mat}{r'}'}"
    #         for wl in [4.23, 6.7, 13.5]:
    #             string += f"  &   {get_optical_constants(mat, wl):.2}".replace(
    #                 "j)", "i"
    #             ).replace("(", "")
    #         string += r"\\"
    #         print(string, file=f)
=======
from periodictable.density import density
from periodictable.xsf import index_of_refraction
import pathlib
import functools
import numpy as np
from periodictable import core, elements, formulas
from rich.pretty import pprint
from scipy.constants import Avogadro
import math

script_dir: pathlib.Path = pathlib.Path(__file__).resolve().parent
data_path = script_dir / "mcn_mat_list.txt"


materials: dict[str, core.Element | formulas.Formula] = dict()
with open(data_path, "r") as f:
    for line in f:
        val = line.strip()
        if core.iselement(val):
            materials[val] = elements.symbol(line.strip())
        else:
            materials[val] = formulas.parse_formula(line.strip())

# for key, value in materials.items():
#     if value.density:
#         pass
#     else:
#         materials[key] = formulas.parse_formula(f'{key}@{value}')
#         print(key, value.density)
densities: dict[str, float] = {
    "Al2O3": 3.97,  # https://chemicalsafety.ilo.org/dyn/icsc/showcard.display?p_card_id=0351
    "NiCr": 8.3,  # https://bgh.de/media/b7/e3/e4/1710317240/24869_BGH_en_US.pdf
    "SiO2": 2.2,  # Crystalline silica https://pubchem.ncbi.nlm.nih.gov/source/hsdb/7168
    "TiO2": 4.17,  # https://pubchem.ncbi.nlm.nih.gov/source/hsdb/869
    "ITO": 7.14,  # https://mds.umicore.com/storage/eom/tfp/4.pdf
    "Ta2O5": 8.2,  # https://www.lesker.com/newweb/deposition_materials/depositionmaterials_evaporationmaterials_1.cfm?pgid=ta4
    "Nb2O5": 4.6,  # https://www.lesker.com/newweb/deposition_materials/depositionmaterials_evaporationmaterials_1.cfm?pgid=Nb2O5
    "NiFe": 8.2,  # approx https://www.kanthal.com/en/knowledge-hub/heating-material-knowledge/resistance-alloys-for-lower-temperature-applications2/nickel-iron-alloys/
    "Y2O3": 5.01,  # https://www.lesker.com/newweb/deposition_materials/depositionmaterials_evaporationmaterials_1.cfm?pgid=yo1
    "C5H8O2": 1.18,  # PMMA https://www.chemicalbook.com/ChemicalProductProperty_EN_CB1221699.htm
    "HSiO": 1.84,  # HSQ https://iopscience-iop-org.ez.library.latrobe.edu.au/article/10.1143/JJAP.18.1931/pdf,
    "Si3N4": 3.18,  # https://www.steeldata.info/semi/demo/help/compounds/120.html
}

for key, value in densities.items():
    materials[key] = formulas.parse_formula(f"{key}@{value}")


def find_nearest(array, value):
    idx = np.searchsorted(array, value, side="left")
    if idx > 0 and (
        idx == len(array)
        or math.fabs(value - array[idx - 1]) < math.fabs(value - array[idx])
    ):
        return array[idx - 1]
    else:
        return array[idx]


@functools.lru_cache
def get_optical_constants(
    compound: str, wavelength: float, density: str | None = None
) -> complex:
    """
    Get the complex refractive index of a compound at a given wavelength.

    Args:
        compound (str): The compound name (e.g., "Ni").
        wavelength (float): The wavelength in nm.

    Returns
    -------
        complex: The complex refractive index.
    """
    compound = str(compound)
    if compound.upper() == "PMMA":
        compound = "C5H8O2"
    if compound in materials.keys():
        density = materials[compound].density

    wavelength_angstrom = wavelength * 1e1  # Convert to Angstrom
    nk = index_of_refraction(compound, density=density, wavelength=wavelength_angstrom)
    return nk.real + abs(nk.imag) * 1j


if __name__ == "__main__":
    import matplotlib

    print(matplotlib.matplotlib_fname())
    # print((formulas.parse_formula("HSiO").molecular_mass / Avogadro) / (7e-24))
    # print(Avogadro)
    # with open("output.txt", "a") as f:
    #     for mat in materials.keys():
    #         string = f"{r'\ce{'}{mat}{r'}'}"
    #         for wl in [4.23, 6.7, 13.5]:
    #             string += f"  &   {get_optical_constants(mat, wl):.2}".replace(
    #                 "j)", "i"
    #             ).replace("(", "")
    #         string += r"\\"
    #         print(string, file=f)
>>>>>>> GRCWA-Compare-Materials/rcwa
