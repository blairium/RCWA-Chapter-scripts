<<<<<<< HEAD
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from colormaps.cmaps import Cmaps
import polars as pl
from rich.pretty import pprint
from thesistools.plotting import add_subfig_label, panel_labeller
from plotting import plot_grating_schematic
from data import find_nearest

plt.style.use("thesis")
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.sans-serif": "mathpazo",
    }
)


def group_roughness(
    subset: pl.DataFrame, unique_vals: dict, key1: str, key2: str | None = None
):
    if not key2:
        subset = subset.filter(
            (
                pl.col(
                    "surface_roughness"
                    if key1 == "sidewall_roughness"
                    else "sidewall_roughness"
                )
                == 0
            )
        )
    grouped = subset.group_by(["height", key1 if key2 is None else key1, key2]).agg(
        [
            pl.col("intensity").mean().alias("mean_intensity"),
            pl.col("intensity").std().alias("std_intensity"),
        ]
    )
    intensity = []
    intensity_err = []
    for r in unique_vals[key1]:
        if key2:
            data = grouped.filter((pl.col(key1) == r) & (pl.col(key2) == r)).sort(
                "height"
            )
        else:
            data = grouped.filter((pl.col(key1) == r)).sort("height")

        # If std_intensity is null (e.g. only 1 run), fill with 0
        mean_intensity = data["mean_intensity"]
        std_intensity = data["std_intensity"].fill_null(0.0)

        intensity.append(np.array(mean_intensity.to_numpy())[0])

        intensity_err.append(np.array(std_intensity.to_numpy())[0])

    return intensity, intensity_err


def group_roughness3d(subset: pl.DataFrame, unique_vals: dict, key1: str, key2):
    grouped = subset.group_by(["height", key1 if key2 is None else key1, key2]).agg(
        [
            pl.col("intensity").mean().alias("mean_intensity"),
            pl.col("intensity").std().alias("std_intensity"),
        ]
    )
    intensity = []
    intensity_err = []
    for r in unique_vals[key1]:
        data = grouped.filter((pl.col(key1) == r)).sort("height")
        for r2 in unique_vals[key2]:
            data = data.filter((pl.col(key2) == r)).sort("height")
            # If std_intensity is null (e.g. only 1 run), fill with 0
            mean_intensity = data["mean_intensity"]
            std_intensity = data["std_intensity"].fill_null(0.0)

            intensity.append(np.array(mean_intensity.to_numpy())[0])

            intensity_err.append(np.array(std_intensity.to_numpy())[0])

    return np.array(intensity).reshape((len(unique_vals[key1]), len(unique_vals[key2])))


def plot_simulation_results_slice(
    csv_path: Path, gh: np.ndarray | list | float
) -> None:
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
    pprint(
        df.columns
    )  # ['material', 'height', 'sidewall_roughness', 'surface_roughness', 'wavelength', 'period', 'membrane', 'm_height', 'intensity']
    # Check if we have multiple wavelengths/periods to decide how to plot

    unique_vals = {}
    for col in df.columns:
        unique_vals[col] = df[col].unique().to_numpy()
    h = find_nearest(unique_vals["height"], gh)
    df = df.filter((pl.col("height") == h))
    if gh == h:
        print(f"{gh} not found, using nearest value: {h} instead.")

    labeller = panel_labeller()
    # colours = Cmaps().glasgow.discrete(
    #     len(unique_vals["sidewall_roughness"]) * len(unique_vals["surface_roughness"])
    # )
    fig, axes = plt.subplots(
        1,
        len(unique_vals["wavelength"]),
        sharey=True,
        # layout="constrained",
    )

    for j, (ax, w) in enumerate(zip(axes.flatten(), unique_vals["wavelength"])):
        for i, mat in enumerate(sorted(unique_vals["material"], key=len)):
            # for j, (sr,swr) in enumerate(zip(unique_vals['surface_roughness'],unique_vals['sidewall_roughness'])):
            # Filter for specific wavelength and period

            subset = df.filter(
                (pl.col("wavelength") == w) & (pl.col("material") == mat)
            )
            intensity, intensity_err = group_roughness(
                subset, unique_vals, "surface_roughness", "sidewall_roughness"
            )
            (
                m,
                (
                    p,
                    _,
                ),
                b,
            ) = ax.errorbar(
                unique_vals["sidewall_roughness"],
                intensity,
                yerr=intensity_err,
                label=f"{mat}: SSWR",
                # color=colours(0),
                marker="o",
                alpha=0.75,
                capsize=5,
                linestyle="none",
            )

            intensity, intensity_err = group_roughness(
                subset, unique_vals, "sidewall_roughness"
            )
            # print(p[0])
            ax.errorbar(
                unique_vals["sidewall_roughness"],
                intensity,
                yerr=intensity_err,
                label=f"{mat}: SWR",
                color=p.get_color(),
                marker="x",
                alpha=0.75,
                capsize=5,
                linestyle="none",
            )

            intensity, intensity_err = group_roughness(
                subset, unique_vals, "surface_roughness"
            )
            ax.errorbar(
                unique_vals["surface_roughness"],
                intensity,
                yerr=intensity_err,
                label=f"{mat}: SR",
                color=p.get_color(),
                marker="s",
                alpha=0.75,
                capsize=5,
                linestyle="none",
            )

        add_subfig_label(ax, labeller.next())
        add_subfig_label(ax, f"{r'$\lambda=$'}{w} nm", align="right", brackets=False)
        ax.set_xlabel("Sidewall Roughness (nm)")
    axes[0].set_ylabel("First-order Diffracted Flux Intensity")
    plt.tight_layout()
    fig.subplots_adjust(right=0.81)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.81, 0.5))
    fname = Path(__file__).resolve().parent.parent / "figures" / f"{csv_path.stem}.pdf"
    plt.savefig(fname)
    fname = Path(__file__).resolve().parent.parent / "figures" / f"{csv_path.stem}.png"
    plt.savefig(fname, dpi=500)
    plt.show()


def plot_mesh(csv_path: Path, gh: np.ndarray | list | float) -> None:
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

    unique_vals = {}
    for col in df.columns:
        unique_vals[col] = df[col].unique().to_numpy()
    h = find_nearest(unique_vals["height"], gh)
    df = df.filter((pl.col("height") == h))
    if gh == h:
        print(f"{gh} not found, using nearest value: {h} instead.")

    labeller = panel_labeller()
    # colours = Cmaps().glasgow
    fig, axes = plt.subplots(
        len(unique_vals["material"]),
        len(unique_vals["wavelength"]),
        # sharey=True,
        layout="constrained",
    )

    for j, (ax, w) in enumerate(zip(axes.flatten(), unique_vals["wavelength"])):
        for i, mat in enumerate(sorted(unique_vals["material"], key=len)):
            subset = df.filter(
                (pl.col("wavelength") == w) & (pl.col("material") == mat)
            )
            intensity_all = group_roughness3d(
                subset, unique_vals, "surface_roughness", "sidewall_roughness"
            )

            pcm = axes[i][j].pcolormesh(
                unique_vals["surface_roughness"],
                unique_vals["sidewall_roughness"],
                intensity_all,
                vmin=0,
                vmax=0.1,
                cmap=Cmaps().glasgow,
            )
            fig.colorbar(pcm, ax=axes[i][j], label="Intensity")
            axes[i][j].set_xlabel("Surface Roughness [nm]")
            axes[i][j].set_ylabel("Sidewall Roughness [nm]")
            add_subfig_label(axes[i][j], labeller.next())
    plt.show()


if __name__ == "__main__":
    file = Path(r"./data/2026-03-19_simulation_results_1.csv")
    plot_mesh(file, 41)
=======
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from colormaps.cmaps import Cmaps
import polars as pl
from rich.pretty import pprint
from thesistools.plotting import add_subfig_label, panel_labeller
from plotting import plot_grating_schematic, colours
from data import find_nearest

plt.style.use("thesis")
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.sans-serif": "mathpazo",
    }
)


def group_roughness(
    subset: pl.DataFrame, unique_vals: dict, key1: str, key2: str | None = None
):
    if not key2:
        subset = subset.filter(
            (
                pl.col(
                    "surface_roughness"
                    if key1 == "sidewall_roughness"
                    else "sidewall_roughness"
                )
                == 0
            )
        )
    grouped = subset.group_by(["height", key1 if key2 is None else key1, key2]).agg(
        [
            pl.col("intensity").mean().alias("mean_intensity"),
            pl.col("intensity").std().alias("std_intensity"),
        ]
    )
    intensity = []
    intensity_err = []
    for r in unique_vals[key1]:
        if key2:
            data = grouped.filter((pl.col(key1) == r) & (pl.col(key2) == r)).sort(
                "height"
            )
        else:
            data = grouped.filter((pl.col(key1) == r)).sort("height")

        # If std_intensity is null (e.g. only 1 run), fill with 0
        mean_intensity = data["mean_intensity"]
        std_intensity = data["std_intensity"].fill_null(0.0)

        intensity.append(np.array(mean_intensity.to_numpy())[0])

        intensity_err.append(np.array(std_intensity.to_numpy())[0])

    return intensity, intensity_err


def group_roughness3d(subset: pl.DataFrame, unique_vals: dict, key1: str, key2):
    grouped = subset.group_by(["height", key1, key2]).agg(
        [
            pl.col("intensity").mean().alias("mean_intensity"),
            pl.col("intensity").std().alias("std_intensity"),
        ]
    )

    intensity = np.zeros((len(unique_vals[key1]), len(unique_vals[key2])))

    for i, r in enumerate(unique_vals[key1]):
        data = grouped.filter((pl.col(key1) == r)).sort("height")
        # for j, r2 in enumerate(unique_vals[key2]):
        #     data = data.filter((pl.col(key2) == r2)).sort("height")
        #     # If std_intensity is null (e.g. only 1 run), fill with 0
        #     mean_intensity = data["mean_intensity"]
        #     # print(r, r2)
        #     # print(data)
        intensity[i] = data["mean_intensity"].to_numpy()

    return intensity


def process(csv_path):
    df = pl.read_csv(csv_path)
    print(df.remove(pl.col("intensity") == 0))


def plot_simulation_results_slice(
    csv_path: Path, gh: np.ndarray | list | float
) -> None:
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
    # ['material', 'height', 'sidewall_roughness', 'surface_roughness', 'wavelength', 'period', 'membrane', 'm_height', 'intensity']
    # Check if we have multiple wavelengths/periods to decide how to plot
    df = df.filter(
        (pl.col("sidewall_roughness") < 6) & (pl.col("surface_roughness") < 6)
    )
    unique_vals = {}
    for col in df.columns:
        unique_vals[col] = df[col].unique().to_numpy()
    h = find_nearest(unique_vals["height"], gh)
    df = df.filter((pl.col("height") == h))
    if gh == h:
        print(f"{gh} not found, using nearest value: {h} instead.")

    labeller = panel_labeller()
    # colours = Cmaps().glasgow.discrete(
    #     len(unique_vals["sidewall_roughness"]) * len(unique_vals["surface_roughness"])
    # )
    fig, axes = plt.subplots(
        1,
        len(unique_vals["wavelength"]),
        sharey=True,
        # layout="constrained",
    )

    for j, (ax, w) in enumerate(zip(axes.flatten(), unique_vals["wavelength"])):
        for i, mat in enumerate(sorted(unique_vals["material"], key=len)):
            # for j, (sr,swr) in enumerate(zip(unique_vals['surface_roughness'],unique_vals['sidewall_roughness'])):
            # Filter for specific wavelength and period

            subset = df.filter(
                (pl.col("wavelength") == w) & (pl.col("material") == mat)
            )
            intensity, intensity_err = group_roughness(
                subset, unique_vals, "surface_roughness", "sidewall_roughness"
            )
            (
                m,
                (
                    p,
                    _,
                ),
                b,
            ) = ax.errorbar(
                unique_vals["sidewall_roughness"],
                intensity,
                yerr=intensity_err,
                label=f"{mat}: All",
                color=colours[mat],
                marker="o",
                alpha=0.75,
                capsize=5,
                linestyle="none",
            )

            intensity, intensity_err = group_roughness(
                subset, unique_vals, "sidewall_roughness"
            )
            # print(p[0])
            ax.errorbar(
                unique_vals["sidewall_roughness"],
                intensity,
                yerr=intensity_err,
                label=f"{mat}: Sidewall",
                color=p.get_color(),
                marker="x",
                alpha=0.75,
                capsize=5,
                linestyle="none",
            )

            intensity, intensity_err = group_roughness(
                subset, unique_vals, "surface_roughness"
            )
            ax.errorbar(
                unique_vals["surface_roughness"],
                intensity,
                yerr=intensity_err,
                label=f"{mat}: Surface",
                color=p.get_color(),
                marker="s",
                alpha=0.75,
                capsize=5,
                linestyle="none",
            )

        add_subfig_label(ax, labeller.next())
        add_subfig_label(ax, f"{r'$\lambda=$'}{w} nm", align="right", brackets=False)
        ax.set_xlabel("Sidewall Roughness (nm)")
    axes[0].set_ylabel("First-order Diffracted Flux Intensity")
    plt.tight_layout()
    fig.subplots_adjust(right=0.81)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.81, 0.5))
    fname = Path(__file__).resolve().parent.parent / "figures" / f"{csv_path.stem}.pdf"
    plt.savefig(fname)
    fname = Path(__file__).resolve().parent.parent / "figures" / f"{csv_path.stem}.png"
    plt.savefig(fname, dpi=500)
    plt.show()


def plot_simulation_results_slice_norm(
    csv_path: Path, gh: np.ndarray | list | float
) -> None:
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
    # ['material', 'height', 'sidewall_roughness', 'surface_roughness', 'wavelength', 'period', 'membrane', 'm_height', 'intensity']
    # Check if we have multiple wavelengths/periods to decide how to plot
    df = df.filter(
        (pl.col("sidewall_roughness") < 6) & (pl.col("surface_roughness") < 6)
    )
    unique_vals = {}
    for col in df.columns:
        unique_vals[col] = df[col].unique().to_numpy()
    h = find_nearest(unique_vals["height"], gh)
    df = df.filter((pl.col("height") == h))
    if gh == h:
        print(f"{gh} not found, using nearest value: {h} instead.")

    labeller = panel_labeller()
    # colours = Cmaps().glasgow.discrete(
    #     len(unique_vals["sidewall_roughness"]) * len(unique_vals["surface_roughness"])
    # )
    fig, axes = plt.subplots(
        1,
        len(unique_vals["wavelength"]),
        sharey=True,
        # layout="constrained",
    )

    for j, (ax, w) in enumerate(zip(axes.flatten(), unique_vals["wavelength"])):
        for i, mat in enumerate(sorted(unique_vals["material"], key=len)):
            # for j, (sr,swr) in enumerate(zip(unique_vals['surface_roughness'],unique_vals['sidewall_roughness'])):
            # Filter for specific wavelength and period

            subset = df.filter(
                (pl.col("wavelength") == w) & (pl.col("material") == mat)
            )
            intensity, intensity_err = group_roughness(
                subset, unique_vals, "surface_roughness", "sidewall_roughness"
            )
            (
                m,
                (
                    p,
                    _,
                ),
                b,
            ) = ax.errorbar(
                unique_vals["sidewall_roughness"],
                intensity / intensity[0],
                yerr=intensity_err,
                label=f"{mat}: Sum",
                color=colours[mat],
                marker="o",
                alpha=0.75,
                capsize=5,
                # linestyle="none",
            )

            intensity, intensity_err = group_roughness(
                subset, unique_vals, "sidewall_roughness"
            )
            # print(p[0])
            ax.errorbar(
                unique_vals["sidewall_roughness"],
                intensity / intensity[0],
                yerr=intensity_err,
                label=f"{mat}: Sidewall",
                color=p.get_color(),
                marker="x",
                alpha=0.75,
                capsize=5,
                # linestyle="none",
            )

            intensity, intensity_err = group_roughness(
                subset, unique_vals, "surface_roughness"
            )
            ax.errorbar(
                unique_vals["surface_roughness"],
                intensity / intensity[0],
                yerr=intensity_err,
                label=f"{mat}: Surface",
                color=p.get_color(),
                marker="s",
                alpha=0.75,
                capsize=5,
                # linestyle="none",
            )

        add_subfig_label(ax, labeller.next())
        add_subfig_label(ax, f"{r'$\lambda=$'}{w} nm", align="right", brackets=False)
        ax.set_xlabel("Sidewall Roughness (nm)")
        # ax.set_ylim(top=1.025)
    axes[0].set_ylabel("First-order Diffracted Flux Intensity [a.u]")
    plt.tight_layout()
    fig.subplots_adjust(right=0.81)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.81, 0.5))
    fname = (
        Path(__file__).resolve().parent.parent / "figures" / f"{csv_path.stem}_norm.pdf"
    )
    plt.savefig(fname)
    fname = (
        Path(__file__).resolve().parent.parent / "figures" / f"{csv_path.stem}_norm.png"
    )
    plt.savefig(fname, dpi=500)
    plt.show()


def plot_mesh(csv_path: Path, gh: np.ndarray | list | float) -> None:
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
    df = df.filter(
        (pl.col("sidewall_roughness") < 6) & (pl.col("surface_roughness") < 6)
    )
    unique_vals = {}
    for col in df.columns:
        unique_vals[col] = df[col].unique().to_numpy()
    h = find_nearest(unique_vals["height"], gh)
    df = df.filter((pl.col("height") == h))

    if gh == h:
        print(f"{gh} not found, using nearest value: {h} instead.")

    labeller = panel_labeller()
    # colours = Cmaps().glasgow
    fig, axes = plt.subplots(
        len(unique_vals["material"]),
        len(unique_vals["wavelength"]),
        # sharey=True,
        layout="constrained",
    )

    for j, (ax, w) in enumerate(zip(axes.flatten(), unique_vals["wavelength"])):
        for i, mat in enumerate(sorted(unique_vals["material"], key=len)):
            subset = df.filter(
                (pl.col("wavelength") == w) & (pl.col("material") == mat)
            )
            intensity_all = group_roughness3d(
                subset, unique_vals, "surface_roughness", "sidewall_roughness"
            )

            pcm = axes[i][j].pcolormesh(
                unique_vals["surface_roughness"],
                unique_vals["sidewall_roughness"],
                intensity_all,
                vmin=0,
                vmax=0.075,
                cmap=Cmaps().glasgow,
            )
            axes[i][j].set_aspect("equal")
            axes[i][j].set_title(f"{w} nm : {mat}")
            # ax.set_ylim(0, 7)
            fig.colorbar(pcm, ax=axes[i][j], label="Intensity")

            # add_subfig_label(axes[i][j], labeller.next())
    fig.supxlabel("Surface Roughness [nm]")
    fig.supylabel("Sidewall Roughness [nm]")
    plt.show()


if __name__ == "__main__":
    # file = Path(r"./data/2026-03-19_simulation_results_1.csv")
    file = Path(r"./data/2026-03-25_simulation_results_2.csv")

    plot_mesh(file, 41)
    # plot_simulation_results_slice_norm(file, 41)
    # plot_simulation_results_slice(file, 41)
    # process(file)

    # df = pl.read_csv(file)
    # df = df.filter((pl.col("wavelength") == 4.23) & (pl.col("material") == "Ni"))

    # print(df.min())
>>>>>>> GRCWA-Compare-Materials/rcwa
