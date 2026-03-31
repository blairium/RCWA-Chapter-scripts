from tools import grating2wafer, wafer2grating, dose_at_wafer
from thesistools.plotting import panel_labeller, add_subfig_label
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import polars as pl
from colormaps.cmaps import Cmaps
from matplotlib.legend_handler import HandlerTuple
from rich.pretty import pprint
from plotting import get_params, colours, names


def plot_4g(
    csv_path: str | Path,
    wavelength: float | list[float],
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
    params = get_params(df)

    fig, axes = plt.subplots(1, len(wavelength), sharey=True)

    labeler = panel_labeller()

    for ax, wl in zip(axes.flatten(), wavelength):
        subset = df.filter((pl.col("wavelength") == wl))
        for i, mat in enumerate(params["material"]):
            data = subset.filter(pl.col("material") == mat).sort("height")
            data = data.filter((pl.col("height") < 60) & (pl.col("height") > 20))
            DE_wafer = dose_at_wafer(
                data["intensity"],
                50,
                "Si3N4",
                293 if wl == 4.23 else 185,
                4,
                1,
            )
            ax.scatter(
                data["height"],
                DE_wafer,
                label=f"{names[mat]}",
                marker="o",
                # linestyles="none",
                s=20,
                alpha=0.75,
                color=colours[mat],
                # facecolor="none",
            )

        ax.set_xlabel("Grating Thickness [nm]")

        ax.legend()
        add_subfig_label(ax, labeler.next())
        add_subfig_label(ax, f"{r'$\lambda=$'}{wl} nm", align="right")
        secax = ax.secondary_xaxis("top", functions=(grating2wafer, wafer2grating))
        secax.set_xlabel("Wafer HP [nm]")
    axes[0].set_ylabel("Relative Fringe Intensity at Aerial Image")
    plt.tight_layout()
    fig_dir = Path(__file__).resolve().parent.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    fname = fig_dir / "MCN_Materials_4-grating-flux.pdf"
    plt.savefig(fname)
    plt.show()


if __name__ == "__main__":
    file = "./data/2026-03-26_simulation_results_0.csv"
    plot_4g(file, [4.23, 6.7])
