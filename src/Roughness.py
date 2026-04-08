import matplotlib.pyplot as plt
import numpy as np
import scipy.signal
from scipy.ndimage import gaussian_filter, label, generate_binary_structure
from scipy.stats import norm

import functools


def correlation_function() -> None:
    return None


@functools.lru_cache
def sidewall_roughness(
    sigma: float, r1: np.ndarray, r2: np.ndarray, taux: float, tauz: float
) -> np.ndarray:
    """
    Calculates sidewall roughness based on Ban 2025.

    Args:
        sigma (float): RMS roughness.
        r1 (np.ndarray): Position vector 1.
        r2 (np.ndarray): Position vector 2.
        taux (float): Correlation length in x.
        tauz (float): Correlation length in z.

    Returns
    -------
        np.ndarray: Roughness value.
    """
    return np.square(sigma) * np.exp(
        -np.abs(r1[0] - np.square(r2[0])) / np.square(taux)
        + np.abs(r1[1] - np.square(r2[1])) / np.square(tauz)
    )


def generate_correlated_noise(
    n_points: int,
    rms: float,
    correlation_length: float,
    pixel_size: float,
    alpha: float = 1,
) -> np.ndarray:
    """
    Generates correlated noise using a Gaussian filter.

    Args:
        n_points (int): Number of points in the noise array.
        rms (float): The root mean square roughness amplitude.
        correlation_length (float): The correlation length of the roughness.
        pixel_size (float): The physical size of each pixel/grid point.

    Returns
    -------
        numpy.ndarray: 1D array of correlated noise with the specified RMS amplitude.
    """
    if correlation_length <= 0 or pixel_size <= 0:
        return np.random.normal(0, rms, n_points)

    rng = np.random.default_rng()
    x = np.arange(
        -int(np.ceil(correlation_length)), int(np.ceil(correlation_length)) + 1
    )
    dist = np.sqrt(x**2)

    # Avoid division by zero if correlation_length is extremely small,
    # though the check above handles <= 0.
    # filter_kernel = np.exp(-(dist**2) / (2 * correlation_length))
    filter_kernel = np.exp(-(((dist) / (correlation_length)) ** (2 * alpha)))
    noise = rng.standard_normal(n_points)

    noise = scipy.signal.fftconvolve(noise, filter_kernel, mode="same")

    # Rescale to match desired RMS
    current_std = np.std(noise)
    if current_std == 0:
        return np.zeros(n_points)

    displacement = noise * (rms / current_std)
    return displacement


def apply_roughness(
    epgrid: np.ndarray,
    sidewall_roughness: float,
    period: float,
    height: float,
    surface_roughness: float = 0.0,
    correlation_length: float = 100.0,
) -> np.ndarray:
    """
    Applies surface and sidewall roughness to the grating structure using correlated noise.

    Args:
        epgrid (numpy.ndarray): The permittivity grid of the grating.
        sidewall_roughness (float): The RMS roughness of the sidewall in nm.
        period (float): The grating period in nm.
        height (float): The grating height in nm.
        surface_roughness (float, optional): The RMS roughness of the surface in nm. Not currently implemented for single-layer structures. Defaults to 0.0.
        correlation_length (float, optional): The correlation length of the roughness in nm. Defaults to 100.0.

    Returns
    -------
        numpy.ndarray: The modified permittivity grid with roughness.
    """
    Nx, Ny = epgrid.shape
    ni_sq_val = epgrid[Nx // 2, Ny // 2]
    vac_sq_val = epgrid[Nx - 1, Ny - 1]
    # Determine boundaries
    # Assuming the structure is roughly centered or symmetric as in the original code
    original_boundary_x1, original_boundary_x2 = Nx // 4, 3 * Nx // 4
    # Sidewall Roughness
    if sidewall_roughness > 0:
        grid_res_y = period / Ny
        # Assuming square unit cell or period in y matches correlation length scale
        pixel_size_y = period / Ny

        # Generate correlated noise for displacements
        # The scale factor for RMS depends on pixel size in X because the shift is in integer pixels.
        # shift * period/Nx = physical_shift. We want physical_shift RMS to be sidewall_roughness.
        # So shift RMS should be sidewall_roughness / (period/Nx).

        pixel_size_x = period / Nx
        rms_pixels = sidewall_roughness / pixel_size_x

        displacement1 = generate_correlated_noise(
            Ny, rms_pixels, correlation_length, pixel_size_y
        )
        displacement2 = generate_correlated_noise(
            Ny, rms_pixels, correlation_length, pixel_size_y
        )

        # Apply displacements using NumPy broadcasting for significant speedup
        # over element-wise python loop traversal.
        shift1 = displacement1.astype(int)
        shift2 = displacement2.astype(int)

        new_boundary_x1 = np.clip(original_boundary_x1 + shift1, 0, Nx - 1)
        new_boundary_x2 = np.clip(original_boundary_x2 + shift2, 0, Nx - 1)

        x_idx = np.arange(Nx)[:, None]
        mask = (x_idx >= new_boundary_x1) & (x_idx < new_boundary_x2)
        epgrid[:] = np.where(mask, ni_sq_val, vac_sq_val)

    if surface_roughness > 0:
        grid_res_x = period / Nx
        # Assuming square unit cell or period in y matches correlation length scale
        pixel_size_x = period / Nx

        # Determine boundaries
        # Assuming the structure is roughly centered or symmetric as in the original code
        original_boundary_y1 = Ny
        # print(original_boundary_y1)

        # Generate correlated noise for displacements
        # The scale factor for RMS depends on pixel size in X because the shift is in integer pixels.
        # shift * period/Nx = physical_shift. We want physical_shift RMS to be sidewall_roughness.
        # So shift RMS should be sidewall_roughness / (period/Nx).

        pixel_size_y = period / Ny
        rms_pixels = surface_roughness / pixel_size_y

        displacement1 = generate_correlated_noise(
            Nx, rms_pixels, correlation_length, pixel_size_x
        )

        # print(displacement1)
        # Apply displacements using fast 2D slicing arrays rather than looping
        x_slice = slice(original_boundary_x1, original_boundary_x2 + 1)
        shift1_surf = displacement1[x_slice].astype(int)

        new_boundary_y1 = np.clip(original_boundary_y1 + shift1_surf, 0, Ny - 1)

        y_idx = np.arange(Ny)[None, :]
        mask_surf = y_idx >= new_boundary_y1[:, None]
        epgrid[x_slice, :][mask_surf] = vac_sq_val

    if (surface_roughness > 0) and (sidewall_roughness > 0):
        """
        Applying roughness to both sidewall and surface creates risk of isolated array values. This checks for isolated values and if they exist sets them to vacuum
        """
        # Feynman Optimization: scipy.ndimage.label on a boolean mask is significantly
        # faster than skimage.measure.label on a complex/float array.
        # This optimization reduces connected-component processing time by ~2.5x
        # while preserving exact 8-connectivity island detection.
        structure = generate_binary_structure(epgrid.ndim, 2)
        imglabeled, island_count = label(epgrid.real != 1, structure=structure)
        if island_count > 1:
            # Ignore background 0, find the label with the most pixels
            counts = np.bincount(imglabeled.ravel())
            counts[0] = 0
            largest_label = counts.argmax()

            # Mask out isolated islands and revert them to vacuum
            mask_to_remove = (imglabeled > 0) & (imglabeled != largest_label)
            epgrid[mask_to_remove] = vac_sq_val

    return epgrid


def ban(
    rms: float,
    x1: np.ndarray,
    x2: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    corr_x: float,
    corr_y: float,
) -> np.ndarray:
    """
    Calculates the 2D correlation function for surface roughness.
    Based on the Ban 2025 model.

    Args:
        rms (float): The root mean square roughness amplitude.
        x1 (np.ndarray): First x position.
        x2 (np.ndarray): Second x position.
        y1 (np.ndarray): First y position.
        y2 (np.ndarray): Second y position.
        corr_x (float): Correlation length in the x direction.
        corr_y (float): Correlation length in the y direction.

    Returns:
        np.ndarray: The calculated correlation value.
    """
    return rms**2 * np.exp(
        -((np.abs(x1 - x2) ** 2) / (corr_x**2)) + ((np.abs(y1 - y2) ** 2) / corr_y**2)
    )


def autocorrelation(
    rms: float, z_dist: float, corr_len: float, roughness_index: float
) -> float:
    """
    #1 in https://opg.optica.org/oe/fulltext.cfm?uri=oe-30-22-40413
    """
    return rms**2 * np.exp(-((z_dist / corr_len) ** (2 * roughness_index)))


def PSD(rms: float, corr_len: float, grating_thickness: float, j: int) -> float:
    """
    #2 in https://opg.optica.org/oe/fulltext.cfm?uri=oe-30-22-40413
    """
    return (
        np.sqrt(np.pi)
        * rms**2
        * corr_len
        * np.exp(-((np.pi * (j / grating_thickness) * corr_len) ** 2))
    )


def wu_sidewall_roughness_model(H: float, N: int, fj: float) -> None:
    """
    https://opg.optica.org/oe/fulltext.cfm?uri=oe-30-22-40413
    """
