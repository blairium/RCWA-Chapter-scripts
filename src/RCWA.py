<<<<<<< HEAD
import grcwa
import numpy as np
from data import get_optical_constants
import functools
from Roughness import apply_roughness


@functools.lru_cache
def build_geomety(
    mat, wavelength, membrane, height, period, nG, theta, phi, m_height, Nx, Ny
):
    # Refractive index for material at specified wavelength.
    refractive_index_grating = get_optical_constants(mat, wavelength)
    if membrane != 0:
        refractive_index_membrane = get_optical_constants(membrane, wavelength)
    refractive_index_vacuum = 1.0
    if period == 0:
        period = 2 * height
    # GRCWA setup
    L1 = [period, 0]
    L2 = [0, period]

    freq = 1.0 / wavelength

    obj = grcwa.obj(nG, L1, L2, freq, theta, phi, verbose=0)

    # Layer definition
    obj.Add_LayerUniform(0, refractive_index_vacuum**2)
    obj.Add_LayerGrid(height, Nx, Ny)
    if m_height != 0:
        obj.Add_LayerGrid(m_height, Nx, Ny)
    obj.Add_LayerUniform(0, refractive_index_vacuum**2)
    obj.Init_Setup()

    # Grating pattern (binary with 50% fill factor)
    epgrid_g = np.ones((Nx, Ny), dtype=complex) * refractive_index_vacuum**2
    epgrid_g[Nx // 4 : 3 * Nx // 4, :] = refractive_index_grating**2
    if membrane != 0:
        return epgrid_g, obj, refractive_index_membrane, period
    else:
        return epgrid_g, obj, None, period


def calculate_first_order_transmission(
    height: float,
    mat: str,
    wavelength: float = 6.7,
    period: float | None = None,
    sidewall_roughness: float = 0.0,
    surface_roughness: float = 0.0,
    nG: int = 51,
    theta: float = 0.0,
    phi: float = 0.0,
    Nx: int = 1000,
    Ny: int = 1000,
    membrane: str | int = 0,
    m_height: float | int = 0,
) -> float:
    """
    Calculates the first-order transmitted diffraction intensity for a binary grating.

    Args:
        height (float): The height of the grating in nm.
        mat (str, optional): Material name for optical constants. Defaults to "Ni".
        wavelength (float, optional): Wavelength in nm. Defaults to 6.7.
        period (float, optional): Grating period in nm. Defaults to 100.0.
        sidewall_roughness (float, optional): RMS roughness of the sidewall in nm. Defaults to 0.0.
        nG (int, optional): Number of Fourier harmonics. Defaults to 51.
        theta (float, optional): Incident angle theta. Defaults to 0.0.
        phi (float, optional): Incident angle phi. Defaults to 0.0.
        Nx (int, optional): Grid size in x. Defaults to 1000.
        Ny (int, optional): Grid size in y. Defaults to 1000.

    Returns
    -------
        float: The first-order transmitted intensity.
    """
    grcwa.set_backend("numpy")
    epgrid_g, obj, refractive_index_membrane, period = build_geomety(
        mat, wavelength, membrane, height, period, nG, theta, phi, m_height, Nx, Ny
    )

    # Apply roughness
    epgrid_g = apply_roughness(
        epgrid_g,
        sidewall_roughness,
        period,
        height,
        surface_roughness=surface_roughness,
    )

    if membrane != 0:
        epgrid_m = np.ones((Nx, Ny), dtype=complex) * refractive_index_membrane**2

        epgrid = np.concatenate((epgrid_g.flatten(), epgrid_m.flatten()))
        obj.GridLayer_geteps(epgrid)
    else:
        obj.GridLayer_geteps(epgrid_g.flatten())

    # Excitation
    planewave = {"p_amp": 0, "s_amp": 1, "p_phase": 0, "s_phase": 0}
    obj.MakeExcitationPlanewave(
        planewave["p_amp"],
        planewave["p_phase"],
        planewave["s_amp"],
        planewave["s_phase"],
        order=0,
    )

    # Solve for transmission
    R_by_order, T_by_order = obj.RT_Solve(byorder=1)

    orders = obj.G

    # Find the index for the (1,0) order
    order_index = np.where(np.all(orders == [1, 0], axis=1))[0][0]

    return float(T_by_order[order_index])


if __name__ == "__main__":
    # Generate and plot a schematic of a rough grating for visualization
    # We will use the parameters from the middle of the height range
    example_height = 50.0
    Nx, Ny = 1000, 1000
    period = 100.0
    refractive_index_grating = get_optical_constants("Ni", 6.7)
    refractive_index_vacuum = 1.0

    # Create the ideal grating grid
    epgrid_g_ideal = np.ones((Nx, Ny), dtype=complex) * refractive_index_vacuum**2
    epgrid_g_ideal[Nx // 4 : 3 * Nx // 4, :] = refractive_index_grating**2

    # Apply roughness
    epgrid_g_rough = apply_roughness(
        epgrid_g_ideal, 3, period, example_height, surface_roughness=3
    )
    from plotting import plot_grating_schematic

    # Plot the schematic
    plot_grating_schematic(
        epgrid_g_rough, period, filename=r"grating_schematic_surface_r.png"
    )
=======
import grcwa
import numpy as np
from data import get_optical_constants
import functools
from Roughness import apply_roughness
from plotting import plot_grating_schematic
import pathlib
import matplotlib.pyplot as plt

dirpath: pathlib.Path = pathlib.Path(__file__).resolve().parent


@functools.lru_cache
def build_geomety(
    mat, wavelength, membrane, height, period, nG, theta, phi, m_height, Nx, Ny
):
    # Refractive index for material at specified wavelength.
    refractive_index_grating = get_optical_constants(mat, wavelength)
    if membrane != 0:
        refractive_index_membrane = get_optical_constants(membrane, wavelength)
    refractive_index_vacuum = 1.0
    if period == 0:
        period = 2 * height
    # GRCWA setup
    L1 = [period, 0]
    L2 = [0, period]

    freq = 1.0 / wavelength

    obj = grcwa.obj(nG, L1, L2, freq, theta, phi, verbose=0)

    # Layer definition
    obj.Add_LayerUniform(0, refractive_index_vacuum**2)
    obj.Add_LayerGrid(height, Nx, Ny)
    if m_height != 0:
        obj.Add_LayerGrid(m_height, Nx, Ny)
    obj.Add_LayerUniform(0, refractive_index_vacuum**2)
    obj.Init_Setup()

    # Grating pattern (binary with 50% fill factor)
    epgrid_g = np.ones((Nx, Ny), dtype=complex) * refractive_index_vacuum**2
    epgrid_g[Nx // 4 : 3 * Nx // 4, :] = refractive_index_grating**2
    # print(epgrid_g.shape)
    if membrane != 0:
        return epgrid_g, obj, refractive_index_membrane, period
    else:
        return epgrid_g, obj, None, period


def calculate_first_order_transmission(
    height: float,
    mat: str,
    wavelength: float = 6.7,
    period: float | None = None,
    sidewall_roughness: float = 0.0,
    surface_roughness: float = 0.0,
    nG: int = 51,
    theta: float = 0.0,
    phi: float = 0.0,
    Nx: int = 1000,
    Ny: int = 1000,
    membrane: str | int = 0,
    m_height: float | int = 0,
) -> float:
    """
    Calculates the first-order transmitted diffraction intensity for a binary grating.

    Args:
        height (float): The height of the grating in nm.
        mat (str, optional): Material name for optical constants. Defaults to "Ni".
        wavelength (float, optional): Wavelength in nm. Defaults to 6.7.
        period (float, optional): Grating period in nm. Defaults to 100.0.
        sidewall_roughness (float, optional): RMS roughness of the sidewall in nm. Defaults to 0.0.
        nG (int, optional): Number of Fourier harmonics. Defaults to 51.
        theta (float, optional): Incident angle theta. Defaults to 0.0.
        phi (float, optional): Incident angle phi. Defaults to 0.0.
        Nx (int, optional): Grid size in x. Defaults to 1000.
        Ny (int, optional): Grid size in y. Defaults to 1000.

    Returns
    -------
        float: The first-order transmitted intensity.
    """
    grcwa.set_backend("numpy")
    epgrid_g, obj, refractive_index_membrane, period = build_geomety(
        mat, wavelength, membrane, height, period, nG, theta, phi, m_height, Nx, Ny
    )

    # Apply roughness

    if (sidewall_roughness > 0) or (surface_roughness > 0):
        epgrid_g = apply_roughness(
            epgrid_g,
            sidewall_roughness,
            period,
            height,
            surface_roughness=surface_roughness,
        )

    if membrane != 0:
        epgrid_m = np.ones((Nx, Ny), dtype=complex) * refractive_index_membrane**2

        epgrid = np.concatenate((epgrid_g.flatten(), epgrid_m.flatten()))
        obj.GridLayer_geteps(epgrid)
    else:
        obj.GridLayer_geteps(epgrid_g.flatten())

    # Excitation
    planewave = {"p_amp": 0, "s_amp": 1, "p_phase": 0, "s_phase": 0}
    obj.MakeExcitationPlanewave(
        planewave["p_amp"],
        planewave["p_phase"],
        planewave["s_amp"],
        planewave["s_phase"],
        order=0,
    )

    # Solve for transmission
    R_by_order, T_by_order = obj.RT_Solve(byorder=1)

    orders = obj.G

    # Find the index for the (1,0) order
    order_index = np.where(np.all(orders == [1, 0], axis=1))[0][0]
    # print(epgrid_g.shape)
    # print(epgrid_g[:, :1:])
    # fig_name = (
    #     dirpath.parent
    #     / "figures"
    #     / f"grating_schematic_surface_r_{surface_roughness}.png"
    # )
    # plot_grating_schematic(epgrid_g, period, height, filename=fig_name)
    # print(fig_name)
    return float(T_by_order[order_index])


if __name__ == "__main__":
    # Generate and plot a schematic of a rough grating for visualization
    # We will use the parameters from the middle of the height range
    example_height = 50.0
    Nx, Ny = 1000, 1000
    period = 100.0
    refractive_index_grating = get_optical_constants("Ni", 6.7)
    refractive_index_vacuum = 1.0

    # Create the ideal grating grid
    epgrid_g_ideal = np.ones((Nx, Ny), dtype=complex) * refractive_index_vacuum**2
    epgrid_g_ideal[Nx // 4 : 3 * Nx // 4, :] = refractive_index_grating**2

    # Apply roughness
    epgrid_g_rough = apply_roughness(
        epgrid_g_ideal, 3, period, example_height, surface_roughness=3
    )
    # I,  = calculate_first_order_transmission(height=50, mat="Ni", period=100)
    from plotting import plot_grating_schematic

    # Plot the schematic
    # fig, ax = plt.subplots()
    # ax.imshow(epgrid_g_rough.real)
    # plt.show()
    plot_grating_schematic(epgrid_g_rough, period, example_height)
>>>>>>> GRCWA-Compare-Materials/rcwa
