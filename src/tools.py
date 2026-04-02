"""A collection of tools to supporting the plotting of diffraction efficency simulations."""

from scipy.constants import elementary_charge
from xraydb import material_mu
import numpy as np

Target_efficiencies = {
    "Gd1": 1.6e7,  # e7 convers from mJ/(sr nm)  to mJ/(sr cm)  https://iopscience.iop.org/article/10.1088/1361-6463/ab4317
    "Gd2": 2.2e7,
    "Tb": 1.8e7,
    "Al": 1.5e7,
    "Mg": 1.5e7,
}


def mem_transmission(hv: float, mem_thick: float, mat: str) -> float:
    """mem_transmission _summary_

    Parameters
    ----------
    hv : float
        Photon Energy
    mem_thick : float
        In nm
    mat : str
        e.g. 'SiO2'

    Returns
    -------
    float
        Fraction of incident flux transmitted
    """
    mem_thick *= 1e-7
    mu = material_mu(mat, hv)
    return np.exp(-mem_thick * mu)


def dose_at_wafer(
    de: float,
    mem_thick: float | None,
    mem_mat: str | None,
    hv: float,
    n: float,
    Dm: float,
):
    """dose_at_wafer _summary_

    Parameters
    ----------
    de : float
        Diffraction Efficency
    mem_thick : float
        Thickness of supporting membrae
    mem_mat : str
        Membrane material
    hv : float
        Photon energy
    n : float
        number of gratings
    Dm : float
        Flux/dose

    Returns
    -------
    _type_
        _description_
    """
    T = 1  # No membrane case
    if mem_thick:
        T = mem_transmission(hv, mem_thick, mem_mat)
        # print(f"Transmission of {mem_mat} at {hv} is {T}")
    return de * T * n**3 * Dm


def wafer2grating(x):
    return 2 * x


def grating2wafer(x):
    return x / 2


def radiance2irradiance(L, Area_r, r):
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


def dose_on_mask(
    de: float, dose_on_wafer: float, transmission: float = 0.815, n: int = 4
) -> float:
    """
    Calculates the dose on the mask.

    :param de: The diffraction efficiency.
    :type de: float
    :param dose_on_wafer: The dose on the wafer.
    :type dose_on_wafer: float
    :param transmission: The transmission of the membrane, by default .815 for 50 nm SiO2 membrane
    :type transmission: float, optional
    :param n: The number of gratings, by default 4
    :type n: int, optional
    :return: The dose on the mask.
    :rtype: float
    """
    return dose_on_wafer / ((n**3) * de * transmission)


def dose_on_wafer(de: float, dose_on_mask: float, transmission: float, n: int = 4):
    """
    Calculates the dose on the wafer.

    :param de: The diffraction efficiency.
    :type de: float
    :param dose_on_mask: The dose on the mask.
    :type dose_on_mask: float
    :param transmission: The transmission of the membrane.
    :type transmission: float
    :param n: The number of gratings, by default 4
    :type n: int, optional
    :return: The dose on the wafer.
    :rtype: float
    """
    return n * de * transmission * dose_on_mask


Si_trans_293 = 0.80056
Si_trans_185 = 0.59805  # 0.023611 Ni 20nm
flux_185 = 173.39556621465
flux_293 = 286


def photons2joules(num_photons, photon_energy):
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


# print(
#     "At 185 eV, from Jeromes paper the dose is",
#     photons2joules(5.85e15, 185) * 1e3,
#     "mJ/s/cm2",
# )
# for key, value in Target_efficiencies.items():
#     print(key, radiance2irradiance(value, ((50e-4) ** 2), 0.1), "mJ/cm")

Dw = 5.46
Dm = 11
te = 1.9
N = 4
T = 0.67279  # 185 eV
eta = 0.06
# print(Dm * (N**3) * T * eta)
# print(10.96 / 1.92)
# print(np.exp((-40e-7) * material_mu("SiO2", 92)))


def dose_on_mask_required(D0: float, de: float, T: float, N: int = 4) -> float:
    """
    Calculates the required dose on the mask.

    :param D0: The resist dose.
    :type D0: float
    :param de: The diffraction efficiency.
    :type de: float
    :param T: The transmission of the membrane.
    :type T: float
    :param N: The number of gratings, by default 4
    :type N: int, optional
    :return: The required dose on the mask.
    :rtype: float
    """
    return D0 / (de * T * (N**3))

def analytical_de(wl:float,t:float,delta_beta:float,f:float=0.5):
    delta,beta = np.real(delta_beta), np.imag(delta_beta)
    A = np.exp(-(2*np.pi*beta*t)/wl)
    phi = (2*np.pi*delta*t)/wl
    if f:
        return ((np.sin(np.pi*f)/np.pi)**2)*(1+A**2-2*A*np.cos(phi))
    else:
        return  (1/np.pi**2)*(1+A**2-2*A*np.cos(phi))
if __name__ == "__main__":
    print(
        dose_at_wafer(
            0.1,
            30,
            "Si3N4",
            293,
            4,
            1,
        )
    )
    print(2**3)
