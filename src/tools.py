"""A collection of tools to supporting the plotting of diffraction efficency simulations."""

from scipy.constants import elementary_charge
from xraydb import material_mu
import numpy as np


class OpticsConstants:
    """Class containing optics and target efficiency constants."""

    Target_efficiencies = {
        "Gd1": 1.6e7,  # e7 convers from mJ/(sr nm)  to mJ/(sr cm)  https://iopscience.iop.org/article/10.1088/1361-6463/ab4317
        "Gd2": 2.2e7,
        "Tb": 1.8e7,
        "Al": 1.5e7,
        "Mg": 1.5e7,
    }
    Si_trans_293 = 0.80056
    Si_trans_185 = 0.59805  # 0.023611 Ni 20nm
    flux_185 = 173.39556621465
    flux_293 = 286


class RadiometryUtils:
    """Class for radiometry calculations."""

    @staticmethod
    def radiance2irradiance(L: float, Area_r: float, r: float) -> float:
        """
        Calculates the irradiance from the radiance.

        :param L: The radiance.
        :type L: float
        :param Area_r: The area of the receiver.
        :type Area_r: float
        :param r: The distance from the source to the receiver.
        :type r: float
        :return: The irradiance.
        :rtype: float
        """
        return L * ((Area_r**2) / (r**2))

    @staticmethod
    def photons2joules(num_photons: float, photon_energy: float) -> float:
        """
        Converts a number of photons to joules.

        :param num_photons: The number of photons.
        :type num_photons: float
        :param photon_energy: The energy of a single photon in eV.
        :type photon_energy: float
        :return: The energy in joules.
        :rtype: float
        """
        return num_photons * photon_energy * elementary_charge


class CoordinateUtils:
    """Class for coordinate scaling between wafer and grating."""

    @staticmethod
    def wafer2grating(x: float) -> float:
        """Scales wafer coordinate to grating coordinate."""
        return 2 * x

    @staticmethod
    def grating2wafer(x: float) -> float:
        """Scales grating coordinate to wafer coordinate."""
        return x / 2


class LithographyDoseCalculator:
    """Class for lithography dose calculations and predictions."""

    def __init__(self, n: int = 4, transmission: float = 0.815):
        """
        Initializes the dose calculator.

        :param n: Number of gratings. Defaults to 4.
        :param transmission: The transmission of the membrane. Defaults to 0.815.
        """
        self.n = n
        self.transmission = transmission

    @staticmethod
    def mem_transmission(hv: float, mem_thick: float, mat: str) -> float:
        """
        Calculates the fraction of incident flux transmitted through a membrane.

        Parameters
        ----------
        hv : float
            Photon Energy in eV
        mem_thick : float
            Thickness of membrane in nm
        mat : str
            Membrane material e.g. 'SiO2'

        Returns
        -------
        float
            Fraction of incident flux transmitted
        """
        mem_thick *= 1e-7  # Convert nm to cm
        mu = material_mu(mat, hv)
        return np.exp(-mem_thick * mu)

    def dose_at_wafer(
        self,
        de: float,
        mem_thick: float | None,
        mem_mat: str | None,
        hv: float,
        Dm: float,
    ) -> float:
        """
        Calculates the dose at the wafer given diffraction efficiency and input flux.

        Parameters
        ----------
        de : float
            Diffraction Efficency
        mem_thick : float | None
            Thickness of supporting membrane in nm.
        mem_mat : str | None
            Membrane material e.g. 'Si3N4'.
        hv : float
            Photon energy in eV.
        Dm : float
            Flux/dose on the mask.

        Returns
        -------
        float
            The dose arriving at the wafer.
        """
        T = 1.0  # No membrane case
        if mem_thick and mem_mat:
            T = self.mem_transmission(hv, mem_thick, mem_mat)

        # Uses the mathematically correct n**3 logic
        return de * T * (self.n**3) * Dm

    def dose_on_mask(self, de: float, dose_on_wafer: float) -> float:
        """
        Calculates the dose on the mask given the dose on the wafer.

        :param de: The diffraction efficiency.
        :type de: float
        :param dose_on_wafer: The dose on the wafer.
        :type dose_on_wafer: float
        :return: The dose on the mask.
        :rtype: float
        """
        return dose_on_wafer / ((self.n**3) * de * self.transmission)

    def dose_on_wafer_from_mask(self, de: float, dose_on_mask: float) -> float:
        """
        Calculates the dose on the wafer from dose on the mask and preset transmission.

        Note: Use `dose_at_wafer` for dynamically calculated transmission.

        :param de: The diffraction efficiency.
        :type de: float
        :param dose_on_mask: The dose on the mask.
        :type dose_on_mask: float
        :return: The dose on the wafer.
        :rtype: float
        """
        # Uses the mathematically correct n**3 logic
        return (self.n**3) * de * self.transmission * dose_on_mask

    def dose_on_mask_required(self, D0: float, de: float, T: float) -> float:
        """
        Calculates the required dose on the mask given a resist dose.

        :param D0: The resist dose.
        :type D0: float
        :param de: The diffraction efficiency.
        :type de: float
        :param T: The transmission of the membrane.
        :type T: float
        :return: The required dose on the mask.
        :rtype: float
        """
        return D0 / (de * T * (self.n**3))


def analytical_de(wl: float, t: float, delta_beta: float, f: float = 0.5) -> float:
    """
    Calculates analytical diffraction efficiency.
    """
    delta, beta = np.real(delta_beta), np.imag(delta_beta)
    A = np.exp(-(2 * np.pi * beta * t) / wl)
    phi = (2 * np.pi * delta * t) / wl
    if f:
        return ((np.sin(np.pi * f) / np.pi) ** 2) * (1 + A**2 - 2 * A * np.cos(phi))
    else:
        return (1 / np.pi**2) * (1 + A**2 - 2 * A * np.cos(phi))


# Backwards compatibility wrappers
def mem_transmission(hv: float, mem_thick: float, mat: str) -> float:
    return LithographyDoseCalculator.mem_transmission(hv, mem_thick, mat)


def dose_at_wafer(
    de: float,
    mem_thick: float | None,
    mem_mat: str | None,
    hv: float,
    n: float,
    Dm: float,
):
    calc = LithographyDoseCalculator(n=int(n))
    return calc.dose_at_wafer(de, mem_thick, mem_mat, hv, Dm)


def wafer2grating(x):
    return CoordinateUtils.wafer2grating(x)


def grating2wafer(x):
    return CoordinateUtils.grating2wafer(x)


def radiance2irradiance(L, Area_r, r):
    return RadiometryUtils.radiance2irradiance(L, Area_r, r)


def dose_on_mask(
    de: float, dose_on_wafer: float, transmission: float = 0.815, n: int = 4
) -> float:
    calc = LithographyDoseCalculator(n=n, transmission=transmission)
    return calc.dose_on_mask(de, dose_on_wafer)


def dose_on_wafer(de: float, dose_on_mask: float, transmission: float, n: int = 4):
    calc = LithographyDoseCalculator(n=n, transmission=transmission)
    return calc.dose_on_wafer_from_mask(de, dose_on_mask)


def dose_on_mask_required(D0: float, de: float, T: float, N: int = 4) -> float:
    calc = LithographyDoseCalculator(n=N)
    return calc.dose_on_mask_required(D0, de, T)


if __name__ == "__main__":
    calc = LithographyDoseCalculator(n=4)
    print(
        calc.dose_at_wafer(
            0.1,
            30,
            "Si3N4",
            293,
            1,
        )
    )
    print(2**3)
