"""
RCWA of a binary transmission grating described by its x-z cross-section.

x is the grating-vector direction, y runs along the lines (invariant) and z is the
film normal, with z = 0 at the base of the grating. Light travels towards -z at
normal incidence with E parallel to the lines (TE) unless TM is requested.

Roughness is applied to the cross-section: the two sidewalls are x_L(z) and x_R(z),
and the top surface is h(x). The cross-section is sliced into thin layers along z.
"""

from dataclasses import dataclass

import grcwa
import numpy as np

from data import get_optical_constants


@dataclass(frozen=True)
class Settings:
    """Numerical and geometric settings shared by every run."""

    n_orders: int = 21  # retained x orders, -10 to +10
    nx: int = 512  # x samples per period
    dz: float = 0.5  # slice thickness for rough gratings [nm]
    ds: float = 0.1  # sampling step of the sidewall noise [nm]
    duty_cycle: float = 0.5
    correlation_length: float = 10.0  # xi in ACF = exp(-(d / xi)^2) [nm]
    membrane_material: str = "Si3N4"
    membrane_thickness: float = 50.0  # [nm]
    seed: int = 20261130


SETTINGS = Settings()


def permittivity(material: str, wavelength: float) -> complex:
    """Relative permittivity n^2 with Im > 0 for loss (the GRCWA convention)."""
    return complex(get_optical_constants(material, wavelength) ** 2)


def correlated_noise(white: np.ndarray, step: float, xi: float, n_out: int) -> np.ndarray:
    """
    Unit-variance Gaussian noise with autocorrelation exp(-(d / xi)^2).

    `white` must hold n_out samples plus the kernel length of padding. The kernel
    exp(-2 (d / xi)^2) gives the stated autocorrelation, and normalising by the
    kernel's L2 norm fixes the ensemble standard deviation (not the sample one).
    """
    half = int(np.ceil(3 * xi / step))
    d = np.arange(-half, half + 1) * step
    kernel = np.exp(-2 * (d / xi) ** 2)
    kernel /= np.sqrt(np.sum(kernel**2))
    return np.convolve(white[: n_out + 2 * half], kernel, mode="valid")


@dataclass
class Profile:
    """One realisation of the line cross-section."""

    x: np.ndarray  # pixel centres [nm]
    z_edges: np.ndarray  # slice boundaries, ascending [nm]
    fill: np.ndarray  # (n_slices, nx) material area fraction of each cell
    z_side: np.ndarray  # sidewall sample heights [nm]
    x_left: np.ndarray
    x_right: np.ndarray
    h_top: np.ndarray  # top surface height at each x [nm]


def line_profile(
    height: float,
    period: float,
    sidewall_rms: float = 0.0,
    surface_rms: float = 0.0,
    realisation: int = 0,
    settings: Settings = SETTINGS,
) -> Profile:
    """
    Build the cross-section of one grating period.

    The same realisation number gives the same underlying noise at every RMS value,
    material and wavelength, so differences between cases are not sampling noise.
    """
    s = settings
    nx = s.nx
    dx = period / nx
    x = (np.arange(nx) + 0.5) * dx
    left = period * (1 - s.duty_cycle) / 2
    right = period * (1 + s.duty_cycle) / 2

    rough = sidewall_rms > 0 or surface_rms > 0
    h_max = height + 5 * surface_rms
    n_side = int(np.ceil(h_max / s.ds)) + 1
    z_side = np.arange(n_side) * s.ds

    rng = np.random.default_rng([s.seed, realisation])
    pad_side = 2 * int(np.ceil(3 * s.correlation_length / s.ds))
    # Top-surface noise is drawn on the same physical step, independent of nx.
    n_top = int(np.ceil(period / s.ds)) + 1
    # Fixed-length draws keep a realisation identical whatever the RMS values are.
    n_long = int(np.ceil((height + 40.0) / s.ds)) + 1
    white = rng.standard_normal((2, n_long + pad_side))
    white_top = rng.standard_normal(n_top + pad_side)

    d_left = sidewall_rms * correlated_noise(white[0], s.ds, s.correlation_length, n_side)
    d_right = sidewall_rms * correlated_noise(white[1], s.ds, s.correlation_length, n_side)
    d_top = surface_rms * np.interp(
        x, np.arange(n_top) * s.ds, correlated_noise(white_top, s.ds, s.correlation_length, n_top)
    )

    x_left = np.clip(left + d_left, 0, period)
    x_right = np.clip(right + d_right, x_left, period)
    h_top = np.clip(height + d_top, 0, h_max)

    if rough:
        inside = (x >= left - 3 * sidewall_rms) & (x <= right + 3 * sidewall_rms)
        top = h_top[inside].max()
        n_slices = int(np.ceil(top / s.dz - 1e-9))
        z_edges = np.arange(n_slices + 1) * s.dz
    else:
        z_edges = np.array([0.0, height])

    fill = np.empty((len(z_edges) - 1, nx))
    for i, (z0, z1) in enumerate(zip(z_edges[:-1], z_edges[1:])):
        zc = 0.5 * (z0 + z1)
        xl = np.interp(zc, z_side, x_left)
        xr = np.interp(zc, z_side, x_right)
        # Exact area fraction of each pixel between the two sidewalls ...
        across = np.clip((np.minimum(x + dx / 2, xr) - np.maximum(x - dx / 2, xl)) / dx, 0, 1)
        # ... and below the top surface.
        below = np.clip((h_top - z0) / (z1 - z0), 0, 1)
        fill[i] = across * below

    return Profile(x, z_edges, fill, z_side, x_left, x_right, h_top)


def first_order_efficiency(
    material: str,
    wavelength: float,
    height: float,
    period: float | None = None,
    membrane: bool = False,
    sidewall_rms: float = 0.0,
    surface_rms: float = 0.0,
    realisation: int = 0,
    settings: Settings = SETTINGS,
    tm: bool = False,
) -> float:
    """Transmitted +1 order efficiency (fraction of incident power)."""
    s = settings
    period = 2 * height if period is None else period
    profile = line_profile(height, period, sidewall_rms, surface_rms, realisation, s)
    eps = permittivity(material, wavelength)

    grcwa.set_backend("numpy")
    # A very small y period pushes every y harmonic out of the truncation, so all
    # retained orders are (m, 0): a one-dimensional grating.
    obj = grcwa.obj(
        s.n_orders, [period, 0], [0, period * 1e-4], 1.0 / wavelength, 0.0, 0.0, verbose=0
    )
    obj.Add_LayerUniform(0, 1.0)
    thicknesses = np.diff(profile.z_edges)
    # GRCWA stacks from the incidence side, so add the top slice first.
    for thickness in thicknesses[::-1]:
        obj.Add_LayerGrid(thickness, s.nx, 1)
    if membrane:
        obj.Add_LayerUniform(s.membrane_thickness, permittivity(s.membrane_material, wavelength))
    obj.Add_LayerUniform(0, 1.0)
    obj.Init_Setup()
    assert np.all(obj.G[:, 1] == 0), "truncation includes y harmonics"

    obj.GridLayer_geteps((1.0 + profile.fill[::-1] * (eps - 1.0)).ravel())
    # (p, s) amplitudes: s is TE, p is TM.
    obj.MakeExcitationPlanewave(int(tm), 0, int(not tm), 0, order=0)
    _, transmitted = obj.RT_Solve(byorder=1)
    index = np.flatnonzero((obj.G[:, 0] == 1) & (obj.G[:, 1] == 0))[0]
    return float(np.real(transmitted[index]))
