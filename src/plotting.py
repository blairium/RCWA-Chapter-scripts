from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from colormaps.cmaps import Cmaps
from matplotlib.legend_handler import HandlerTuple
from rich.pretty import pprint
from thesistools.plotting import add_subfig_label, panel_labeller

plt.style.use("thesis")
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.sans-serif": "mathpazo",
    }
)

colours = {
    "Ni": "#361338",
    "Ni3Al": "#065A82",
    "W": "#735704",
    "Cu": "#652211",
    "NiFe": "#FFD166",
    "Fe": "#E08D79",
    "Cr": "#361338",
    "NiCr": "#7eaeb9",
    "SiO2": "#dbd3ff",
    "C5H8O2": "#702c06",
}


def names(name: str) -> str:
    ndict = {"NiCr": "NiCr", "SiO2": "HSQ", "C5H8O2": "PMMA", "Ni3Al": r"Ni$_3$Al"}
    if name in ndict.keys():
        return ndict[name]
    else:
        return name


def plot_grating_schematic(
    epgrid: np.ndarray,
    period: float,
    height: float,
    filename: str | None = None,
) -> None:
    """
    Plots a schematic of the grating structure with axes in nanometers.

    Args:
        epgrid (numpy.ndarray): The permittivity grid of the grating.
        period (float): The grating period in nm.
        filename (str, optional): The name of the file to save the plot to. Defaults to "grating_schematic.png".
    """
    plt.figure(figsize=(8, 8))
    # We plot the real part of the permittivity grid.
    plt.imshow(
        np.real(epgrid.T), origin="lower", cmap="viridis", extent=[0, period, 0, height]
    )
    plt.colorbar(label="Real part of Permittivity")
    plt.xlabel("x (nm)")
    plt.ylabel("y (nm)")
    plt.title("Grating Structure Schematic (Unit Cell)")
    # plt.gca().set_aspect("equal", adjustable="box")
    if filename:
        plt.savefig(filename)
        plt.close()
    else:
        plt.show()
    # plt.show()


def plot_simulation_results(csv_path: str | Path) -> None:
    """
    Plots the simulation results from the CSV file.

    Args:
        csv_path (str | Path): Path to the results CSV file.
    """
    df = pl.read_csv(csv_path)
    # Check if we have multiple wavelengths/periods to decide how to plot
    wavelengths = df["wavelength"].unique().to_list()
    periods = df["period"].unique().to_list()
    roughnesses = df["roughness"].unique().to_list()

    # Simple plot: Intensity vs Height for different roughnesses (for first wavelength/period)
    # This is just a demonstration plot

    if not wavelengths or not periods:
        print("No data found.")
        return

    w = wavelengths[0]
    p = periods[0]

    # Filter for specific wavelength and period
    subset = df.filter((pl.col("wavelength") == w) & (pl.col("period") == p))

    # Group by height and roughness to calculate mean and std dev
    # We group by 'height' and 'roughness' (and keep 'wavelength' and 'period' which are constant here)
    grouped = subset.group_by(["height", "roughness"]).agg(
        [
            pl.col("intensity").mean().alias("mean_intensity"),
            pl.col("intensity").std().alias("std_intensity"),
        ]
    )

    plt.figure(figsize=(10, 6))

    for r in roughnesses:
        data = grouped.filter(pl.col("roughness") == r).sort("height")

        # If std_intensity is null (e.g. only 1 run), fill with 0
        mean_intensity = data["mean_intensity"]
        std_intensity = data["std_intensity"].fill_null(0.0)

        plt.errorbar(
            data["height"],
            mean_intensity,
            yerr=std_intensity,
            label=f"Roughness {r} nm",
            marker="o",
            capsize=5,
            linestyle="none",
        )

    plt.xlabel("Height (nm)")
    plt.ylabel("Mean Intensity")
    plt.title(f"Diffraction Efficiency vs Height\n(Wavelength={w} nm, Period={p} nm)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_simulation_results_all(csv_path: str | Path) -> None:
    """
    Plots the simulation results from the CSV file.

    Args:
        csv_path (str | Path): Path to the results CSV file.
    """
    df = pl.read_csv(csv_path)
    # Check if we have multiple wavelengths/periods to decide how to plot
    wavelengths = df["wavelength"].unique().to_list()
    periods = df["period"].unique().to_list()
    roughnesses = df["roughness"].unique().to_list()
    # Simple plot: Intensity vs Height for different roughnesses (for first wavelength/period)
    # This is just a demonstration plot

    if not wavelengths or not periods:
        print("No data found.")
        return

    labeller = panel_labeller()
    fig, axes = plt.subplots(
        len(wavelengths),
        len(periods),
        figsize=(12, 8),
        sharey=True,
        layout="constrained",
    )

    for i, w in enumerate(wavelengths):
        for j, p in enumerate(periods):
            # Filter for specific wavelength and period
            subset = df.filter((pl.col("wavelength") == w) & (pl.col("period") == p))

            # Group by height and roughness to calculate mean and std dev
            # We group by 'height' and 'roughness' (and keep 'wavelength' and 'period' which are constant here)
            grouped = subset.group_by(["height", "roughness"]).agg(
                [
                    pl.col("intensity").mean().alias("mean_intensity"),
                    pl.col("intensity").std().alias("std_intensity"),
                ]
            )

            for r in roughnesses:
                data = grouped.filter(pl.col("roughness") == r).sort("height")
                grouped.filter(pl.col("roughness") == 0).sort("height")

                # If std_intensity is null (e.g. only 1 run), fill with 0
                mean_intensity = data["mean_intensity"]
                std_intensity = data["std_intensity"].fill_null(0.0)

                axes[i][j].errorbar(
                    data["height"],
                    (mean_intensity),
                    yerr=(std_intensity),
                    label=f"Roughness {r} nm",
                    marker="o",
                    capsize=5,
                    linestyle="none",
                )
                axes[i][j].set_title(
                    f"{r'$\eta$'} vs {r'$G_H$'}\n({r'$\lambda$'}={w} nm, P={p} nm)",
                    fontsize=8,
                )
    for ax in axes.flatten():
        add_subfig_label(ax, labeller.next())
        ax.set_xlabel("Height (nm)")
        ax.set_ylabel("Intensity")
        ax.set_ylim(0, 0.18)
        ax.legend()

    plt.show()


def plot_simulation_results_slice(csv_path: str | Path, gh: np.ndarray | list) -> None:
    """
    Plots simulation results focused on specific grating heights.

    Parameters
    ----------
    csv_path : str | Path
        Path to the results CSV file.
    gh : np.ndarray | list
        List or array of grating heights to filter by and plot.
    """
    df = pl.read_csv(csv_path)
    # Check if we have multiple wavelengths/periods to decide how to plot
    wavelengths = df["wavelength"].unique().to_list()
    periods = df["period"].unique().to_list()
    roughnesses = df["roughness"].unique().to_list()
    # Simple plot: Intensity vs Height for different roughnesses (for first wavelength/period)
    # This is just a demonstration plot

    if not wavelengths or not periods:
        print("No data found.")
        return

    labeller = panel_labeller()
    fig, axes = plt.subplots(
        len(wavelengths),
        len(periods),
        figsize=(12, 8),
        sharey=True,
        layout="constrained",
    )
    colours = Cmaps().glasgow.discrete(len(gh))
    # cmap = mpl.colormaps["plasma"]

    for i, w in enumerate(wavelengths):
        for j, p in enumerate(periods):
            # Filter for specific wavelength and period
            for k, h in enumerate(gh):
                subset = df.filter(
                    (pl.col("wavelength") == w)
                    & (pl.col("period") == p)
                    & (pl.col("height") == h)
                )

                # Group by height and roughness to calculate mean and std dev
                # We group by 'height' and 'roughness' (and keep 'wavelength' and 'period' which are constant here)
                grouped = subset.group_by(["height", "roughness"]).agg(
                    [
                        pl.col("intensity").mean().alias("mean_intensity"),
                        pl.col("intensity").std().alias("std_intensity"),
                    ]
                )

                intensity = []
                intensity_err = []
                for r in roughnesses:
                    data = grouped.filter(pl.col("roughness") == r).sort("height")
                    ideal = grouped.filter(pl.col("roughness") == 0).sort("height")

                    # If std_intensity is null (e.g. only 1 run), fill with 0
                    mean_intensity = data["mean_intensity"]
                    std_intensity = data["std_intensity"].fill_null(0.0)

                    intensity.append(np.array(mean_intensity.to_numpy())[0])

                    intensity_err.append(np.array(std_intensity.to_numpy())[0])

                axes[i][j].errorbar(
                    roughnesses,
                    intensity,
                    yerr=intensity_err,
                    label=f"{r'$g_h$'} = {h} nm",
                    color=colours(k),
                    marker="o",
                    alpha=0.75,
                    capsize=5,
                    linestyle="none",
                )
                axes[i][j].set_title(
                    f"{r'$\eta$'} vs {r'$G_H$'}\n({r'$\lambda$'}={w} nm, P={p} nm)",
                    fontsize=8,
                )

    for ax in axes.flatten():
        add_subfig_label(ax, labeller.next())
        ax.set_xlabel("Sidewall Roughness (nm)")
        ax.set_ylabel("First-order Diffracted Flux Intensity")
        # ax.set_ylim(0, 0.18)
        ax.legend()
    # fig.suptitle(f"{ghv} nm grating height")
    plt.show()


def get_params(df: pl.DataFrame) -> dict[str, list]:
    """
    Extracts unique sorted parameters from a simulation DataFrame.

    Args:
        df (pl.DataFrame): Polars DataFrame of simulation results.

    Returns:
        dict[str, list]: Dictionary of parameter names and their unique sorted values.
    """
    params: dict[str, list] = {}
    for col in df.columns:
        if col == "intensity":
            pass
        else:
            params[col] = sorted(df[col].unique().to_list())
    return params


def plot_simulation_result_mat(
    csv_path: str | Path,
    wavelength: float | list[float],
    period: float | list[float] | None = None,
    roughness: float | None = None,
    topk: int | None = None,
    mats: list[str] | None = None,
) -> None:
    """
    Plots the simulation results for multiple materials.

    Args:
        csv_path (str | Path): Path to the results CSV file.
        wavelength (float | list[float]): Wavelength(s) to plot.
        period (float | list[float] | None, optional): Grating period(s). Defaults to None.
        roughness (float | None, optional): Specific roughness value to filter. Defaults to None.
        topk (int | None, optional): If provided, filters to top k performing materials. Defaults to None.
        mats (list[str] | None, optional): Specific materials to plot. Defaults to None.
    """
    df = pl.read_csv(csv_path).unique()
    if period:
        df = df.filter((pl.col("period") == period))
    else:
        df = df.drop("period")
    params = get_params(df)

    fig, axes = plt.subplots(1, len(wavelength), sharey=True)

    labeler = panel_labeller()
    if topk:
        sub = df.filter((pl.col("wavelength").is_in(wavelength)))
        sub = sub.filter((pl.col("height").is_in([40, 41])))
        sub = sub.select(pl.all().top_k_by("intensity", topk * len(wavelength)))
        params["material"] = get_params(sub)["material"]

    if mats:
        params["material"] = mats
    for ax, wl in zip(axes.flatten(), wavelength):
        subset = df.filter((pl.col("wavelength") == wl))
        # colours = Cmaps().glasgow.discrete(6 if mats else len(params["material"]))
        for i, mat in enumerate(params["material"]):
            data = subset.filter(pl.col("material") == mat).sort("height")
            data = data.filter(
                # (pl.col("height") < 60)
                # & (pl.col("height") > 20)
                (pl.col("surface_roughness") == 0) & (pl.col("sidewall_roughness") == 0)
            )
            # data = data.filter((pl.col("height") < 60) & (pl.col("height") > 20))
            ax.scatter(
                data["height"],
                data["intensity"],
                label=f"{names(mat)}",
                marker="o",
                # linestyle="none",
                s=15,
                facecolors=colours[mat],
                edgecolors="none",
                alpha=0.75,
            )

        # ax.set_xlim(20, 60)
        ax.set_xlabel("Grating Thickness [nm]")
        axes[0].set_ylabel("First-Order Diffraction Efficiency")
        # ax.legend(ncol=4)
        if topk or mats:
            ax.legend(loc=(0, 0.55))
        add_subfig_label(ax, labeler.next())
        add_subfig_label(ax, f"{r'$\lambda=$'}{wl} nm", align="right", brackets=False)
        # ax.set_ylim(-0.005, 0.12)
    plt.tight_layout()
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fname = fig_dir / "MCN_Materials_DE1_aspect1_HPtop5mats.pdf"
    plt.savefig(fname)
    plt.show()


def plot_braig(
    csv_path: str | Path,
    period: float | list[float] | None = None,
    roughness: float | None = None,
    mats: list[str] | None = None,
) -> None:
    """
    Plots the simulation results for multiple materials.

    Args:
        csv_path (str | Path): Path to the results CSV file.
        wavelength (float | list[float]): Wavelength(s) to plot.
        period (float | list[float] | None, optional): Grating period(s). Defaults to None.
        roughness (float | None, optional): Specific roughness value to filter. Defaults to None.
        topk (int | None, optional): If provided, filters to top k performing materials. Defaults to None.
        mats (list[str] | None, optional): Specific materials to plot. Defaults to None.
    """
    df = pl.read_csv(csv_path)
    if period:
        df = df.filter((pl.col("period") == period))
    else:
        df = df.drop("period")
    get_params(df)

    fig, ax = plt.subplots()
    de_braig = (
        np.array([20.7, 24.2, 26.5, 27.7, 28.3, 28.6, 28.4, 28.0, 27.3, 26.3, 25.1])
        / 100
    )
    wl_braig = np.arange(5, 7.51, 0.25)
    # colours = Cmaps().glasgow.discrete(6 if mats else len(params["material"]))

    data = df.sort("height")
    # data = data.filter((pl.col("height") < 60) & (pl.col("height") > 20))
    ax.scatter(wl_braig, de_braig, marker="s", s=20, label="Braig et al.")
    ax.scatter(
        data["wavelength"],
        data["intensity"],
        marker="o",
        label="RCWA",
        # linestyles="none",
        s=20,
    )
    ax.axvline(4.3, 0, 1, linestyle="dashed", label="Carbon K-Edge")
    # ax.set_xlim(20, 60)
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("First-Order Diffraction Efficiency")

    plt.tight_layout()
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fname = fig_dir / "de_vs_wl.pdf"
    plt.savefig(fname)
    plt.show()


def plot_simulation_result_mem(
    csv_path: str | Path,
    mem_csv_path: str | Path,
    wavelength: float | list[float],
    mats: list[str] | None = None,
    roughness: float | None = None,
    topk: int | None = None,
) -> None:
    """
    Plots the simulation results comparing grating with and without a membrane.

    Args:
        csv_path (str | Path): Path to the results CSV file (without membrane).
        mem_csv_path (str | Path): Path to the results CSV file (with membrane).
        wavelength (float | list[float]): Wavelength(s) to plot.
        mats (list[str] | None, optional): Materials to plot. Defaults to None.
        roughness (float | None, optional): Specific roughness value to filter. Defaults to None.
        topk (int | None, optional): If provided, filters to top k performing materials. Defaults to None.
    """
    df = pl.read_csv(csv_path)
    df = df.drop("period")

    df_mem = pl.read_csv(mem_csv_path)
    df_mem = df_mem.drop("period")

    params = get_params(df)

    fig, axes = plt.subplots(1, len(wavelength), sharey=True)
    if mats:
        params["material"] = mats

    labeler = panel_labeller()
    for ax, wl in zip(axes.flatten(), wavelength):
        subset = df.filter((pl.col("wavelength") == wl))
        mem_subset = df_mem.filter((pl.col("wavelength") == wl))

        p1 = []
        p2 = []
        for i, mat in enumerate(params["material"]):
            if mat not in mats:
                pass
            else:
                data = (
                    subset.filter(
                        (pl.col("material") == mat)
                        & (pl.col("surface_roughness") == 0)
                        & (pl.col("sidewall_roughness") == 0)
                    )
                    .unique()
                    .sort("height")
                )
                mem_data = (
                    mem_subset.filter(
                        (pl.col("material") == mat)
                        & (pl.col("surface_roughness") == 0)
                        & (pl.col("sidewall_roughness") == 0)
                    )
                    .unique()
                    .sort("height")
                )
                # data = data.filter((pl.col("height") < 60) & (pl.col("height") > 20))
                if mat in ["Cu", "Fe", "NiFe"]:
                    pass
                else:
                    p1.append(
                        mlines.Line2D(
                            [],
                            [],
                            color=colours[mat],
                            linewidth=2,
                        )
                    )
                    ax.plot(
                        data["height"][::5],
                        data["intensity"][::5],
                        label=f"{names(mat)}",
                        # marker="o",
                        linewidth=2,
                        # s=20,
                        # facecolors="none",
                        # edgecolors=colours(i),
                        color=colours[mat],
                        # alpha=0.75,
                    )

                    p2.append(
                        mlines.Line2D(
                            [],
                            [],
                            linestyle="dotted",
                            color=colours[mat],
                            linewidth=2,
                        )
                    )
                    ax.plot(
                        mem_data["height"][::5],
                        mem_data["intensity"][::5],
                        # label=f"{mat} ({r'$50$ nm Si$_3$N$_4$'} membrane)",
                        # marker="s",
                        linewidth=2,
                        # s=20,
                        # facecolors="none",
                        # edgecolors=colours(i),
                        color=colours[mat],
                        linestyle="dotted",
                        # alpha=0.75,
                    )

        # ax.set_xlim(20, 60)
        ax.set_xlabel("Grating Thickness [nm]")
        axes[0].set_ylabel("First-Order Diffraction Efficiency")
        # ax.legend(ncol=4)

        ax.legend(
            [(p1[i], p2[i]) for i in range(len(mats))],
            [f"{names(mat)} (Mem)" for mat in mats],
            numpoints=1,
            handler_map={tuple: HandlerTuple(ndivide=None)},
        )
        add_subfig_label(ax, labeler.next())
        add_subfig_label(ax, f"{r'$\lambda=$'}{wl} nm", align="right")
    plt.tight_layout()
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fname = fig_dir / "MCN_Materials_DE1_Aspect1_HP_mem_50nm_Si3N4.pdf"
    plt.savefig(fname)
    plt.show()


def plot_simulation_result_aspect(
    csv_path: str | Path,
    wavelength: float | list[float],
    roughness: float | None = None,
    topk: int | None = None,
    mats: list[str] | None = None,
) -> None:
    """
    Plots simulation results, focusing on aspects (scatter plot).

    Args:
        csv_path (str | Path): Path to the results CSV file.
        wavelength (float | list[float]): Wavelength(s) to plot.
        roughness (float | None, optional): Specific roughness value to filter. Defaults to None.
        topk (int | None, optional): If provided, filters to top k performing materials. Defaults to None.
        mats (list[str] | None, optional): Materials to plot. Defaults to None.
    """
    df = pl.read_csv(csv_path)
    df = df.drop("period")

    params = get_params(df)

    fig, axes = plt.subplots(1, len(wavelength), sharey=True)

    if roughness is None:
        df = df.filter((pl.col("roughness") == 0))
    if topk:
        sub = df.filter((pl.col("wavelength").is_in(wavelength)))
        sub = sub.filter((pl.col("height").is_in([39.40, 41])))
        sub = sub.select(pl.all().top_k_by("intensity", topk))
        params["material"] = get_params(sub)["material"]
    if mats:
        params["material"] = mats
    labeler = panel_labeller()

    for ax, wl in zip(axes.flatten(), wavelength):
        subset = df.filter((pl.col("wavelength") == wl))

        colours = Cmaps().glasgow.discrete(6 if mats else len(params["material"]))
        for i, mat in enumerate(params["material"]):
            data = subset.filter(pl.col("material") == mat).sort("height")

            data = data.filter(
                (pl.col("height") < 60)
                & (pl.col("height") > 20)
                & (pl.col("surface_roughness") == 0)
                & (pl.col("sidewall_roughness") == 0)
            )
            if mat in ["Cu", "Fe", "NiFe"]:
                pass
            else:
                ax.scatter(
                    data["height"],
                    data["intensity"],
                    label=f"{mat}",
                    marker="o",
                    linewidths=1.5,
                    s=20,
                    facecolors="none",
                    edgecolors=colours(i),
                    # color=colours(i),
                    # alpha=0.75,
                )
        # ax.set_xlim(20, 60)
        ax.set_xlabel("Grating Thickness [nm]")
        axes[0].set_ylabel("First-Order Diffraction Efficiency")
        # ax.legend(ncol=4)

        ax.legend()
        add_subfig_label(ax, labeler.next())
        add_subfig_label(ax, f"{r'$\lambda=$'}{wl} nm", align="right")
        ax.set_ylim(0, 0.13)
    plt.tight_layout()
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fname = fig_dir / "MCN_Materials_DE1_Aspect1_HP_mem.pdf"
    plt.savefig(fname)
    plt.show()


def sort_df(
    csv_path: str | Path,
    wavelength: float | list[float],
    period: float | None = None,
    roughness: float | None = None,
    topk: int | None = None,
) -> None:
    """
    Sorts and prints the simulation DataFrame for debugging/inspection.

    Args:
        csv_path (str | Path): Path to the results CSV file.
        wavelength (float | list[float]): Wavelength(s) to filter.
        period (float | None, optional): Grating period. Defaults to None.
        roughness (float | None, optional): Specific roughness value to filter. Defaults to None.
        topk (int | None, optional): Limit to top k results. Defaults to None.
    """
    df = pl.read_csv(csv_path)
    if period:
        df = df.filter((pl.col("period") == period))
    else:
        df = df.drop("period")
    get_params(df)

    if roughness is None:
        df = df.filter((pl.col("roughness") == 0))

    for wl in wavelength:
        subset = df.filter(
            (pl.col("wavelength") == wl) & (pl.col("height").is_in([39.40, 41]))
        )

        pprint(subset.sort("intensity"))


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent.parent

    # braig = script_dir / "data" / "2026-04-06_simulation_results_2.csv"
    # plot_braig(braig)
    # plot_simulation_result_mem(
    #     "./data/2026-07-01_simulation_results_1.csv",
    #     "./data/2026-07-01_simulation_results_Si3N4_membrane_0.csv",
    #     [4.23, 6.7],
    #     mats=["Ni", "W", "Ni3Al"],
    # )
    file = (
        "./data/2026-07-01_simulation_results_1.csv"  # results should be the same as 0
    )
    plot_simulation_result_mat(
        file,
        [4.23, 6.7],
        mats=["Ni", "Cu", "Ni3Al", "Fe", "W", "SiO2", "C5H8O2"],  #
    )
