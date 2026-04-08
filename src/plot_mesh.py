from pathlib import Path
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from data import find_nearest
from colormaps.cmaps import Cmaps
from plot_roughness_figs import group_roughness3d


def plot_mesh(csv_path: Path) -> None:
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
    df = df.drop(['material',  'sidewall_roughness',
                 'surface_roughness', 'wavelength', 'membrane', 'm_height',])

    # colours = Cmaps().glasgow
    fig, ax = plt.subplots()
    y, x = df["height"].unique().to_numpy(
    ),        df["duty_cycle"].unique().to_numpy()
    Z = df['intensity'].to_numpy().reshape(
        (len(y), len(x)))
    print(np.shape(Z))
    pcm = ax.pcolormesh(x, y,
                        Z,
                        # vmin=0,
                        # vmax=0.075,
                        cmap=Cmaps().glasgow,
                        )
    # ax.set_aspect("equal")

    # ax.set_ylim(0, 7)
    fig.colorbar(pcm, ax=ax, label="Intensity")

    # add_subfig_label(axes[i][j], labeller.next())
    fig.supxlabel("Thickness [nm]")
    fig.supylabel("Duty Cycle")
    plt.show()


if __name__ == '__main__':
    file = Path('./data/2026-04-07_simulation_results_1.csv')
    plot_mesh(file)
