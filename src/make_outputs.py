"""
Turn data/rerun into the thesis figures, table rows and quoted numbers.

    uv run python src/make_outputs.py

Writes figures/rerun/*.pdf and figures/rerun/summary.txt.
"""

import pathlib

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from thesistools.plotting import add_subfig_label, panel_labeller
from uncertainties import ufloat

from cross_section import SETTINGS
from data import get_optical_constants
from plotting import colours  # also applies the thesis plot style
from tools import analytical_de

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "rerun"
OUT = ROOT / "figures" / "rerun"

WAVELENGTHS = [4.23, 6.7]
PHOTON_ENERGY = {4.23: 293, 6.7: 185}
colours = {**colours, "PMMA": "#6b6b6b", "HSQ": "#8d7fd0", "SiO2": "#dbd3ff"}
NAMES = {"Ni3Al": r"Ni$_3$Al", "C5H8O2": "PMMA", "SiO2": r"SiO$_2$"}

# Dose arithmetic.
N_GRATINGS = 4
REALISATIONS = 100
MASK_IRRADIANCE = ufloat(365, 17)  # mJ cm^-2 s^-1, 250 l/mm grating
IRDS_DOSE = 112.0  # mJ cm^-2
DIAMOND_DOSE = ufloat(370, 20) * 1e3  # mJ cm^-2


def name(material: str) -> str:
    return NAMES.get(material, material)


def panels(ylabel: str):
    """Two side-by-side panels, one per wavelength, as in the earlier thesis figures."""
    fig, axes = plt.subplots(1, 2, sharey=True)
    axes[0].set_ylabel(ylabel)
    return fig, axes


def label_panels(axes, brackets: bool = False):
    """(a)/(b) top left and the wavelength top right, inside each panel."""
    labeller = panel_labeller()
    for ax, wl in zip(axes, WAVELENGTHS):
        add_subfig_label(ax, labeller.next())
        add_subfig_label(ax, rf"$\lambda=${wl} nm", align="right", brackets=brackets)


def save(fig, filename: str):
    fig.tight_layout()
    fig.savefig(OUT / filename)
    plt.close(fig)


def series(df: pl.DataFrame, material: str, wl: float, membrane: bool, hmin: int, hmax: int):
    d = df.filter(
        (pl.col("material") == material)
        & (pl.col("wavelength") == wl)
        & (pl.col("membrane") == membrane)
        & pl.col("height").is_between(hmin, hmax)
    ).sort("height")
    return d["height"].to_numpy(), d["intensity"].to_numpy()


def efficiency_figure(df, materials, hmin, hmax, filename):
    fig, axes = panels("First-Order Diffraction Efficiency")
    for ax, wl in zip(axes, WAVELENGTHS):
        for m in materials:
            h, eta = series(df, m, wl, False, hmin, hmax)
            ax.scatter(h, eta, s=15, color=colours[m], label=name(m), edgecolors="none", alpha=0.75)
        ax.set_xlabel("Grating Thickness [nm]")
        ax.legend(loc=(0, 0.45))
    label_panels(axes)
    save(fig, filename)


def membrane_figure(df):
    materials = ["Ni", "W", "Ni3Al"]
    fig, axes = panels("First-Order Diffraction Efficiency")
    for ax, wl in zip(axes, WAVELENGTHS):
        handles = []
        for m in materials:
            for membrane, style in ((False, "-"), (True, ":")):
                h, eta = series(df, m, wl, membrane, 20, 150)
                ax.plot(h, eta, style, color=colours[m], lw=2)
            handles.append(
                tuple(Line2D([], [], color=colours[m], lw=2, ls=ls) for ls in ("-", ":"))
            )
        ax.set_xlabel("Grating Thickness [nm]")
        ax.legend(
            handles,
            [f"{name(m)} (Mem)" for m in materials],
            handler_map={tuple: HandlerTuple(ndivide=None)},
            loc="lower right",
        )
    label_panels(axes, brackets=True)
    save(fig, "MCN_Materials_DE1_Aspect1_HP_mem_50nm_Si3N4.pdf")


def flux_figure(df):
    materials = ["Ni", "NiCr", "W", "HSQ", "PMMA", "Ni3Al"]
    fig, axes = panels("Relative Fringe Intensity at Aerial Image")
    for ax, wl in zip(axes, WAVELENGTHS):
        for m in materials:
            h, eta = series(df, m, wl, True, 20, 60)
            ax.scatter(h, eta * N_GRATINGS**2, color=colours[m], label=name(m), alpha=0.75)
        ax.axvline(40, ls="--", color="#AAACB0")
        ax.set_xlabel("Grating Thickness [nm]")
        ax.legend(loc=(0.005, 0.45))
        # Horizontal/vertical (column and row) half-pitch, not the diagonal one.
        top = ax.secondary_xaxis("top", functions=(lambda x: x / 2, lambda x: 2 * x))
        top.set_xlabel("Wafer HP [nm]")
    label_panels(axes, brackets=True)
    save(fig, "MCN_Materials_4-grating-flux.pdf")


def rough_stats(df, material, wl, membrane, kind, rms):
    """Mean and standard deviation of the efficiency over realisations."""
    sw = rms if kind in ("sidewall", "both") else 0.0
    sr = rms if kind in ("surface", "both") else 0.0
    values = df.filter(
        (pl.col("material") == material)
        & (pl.col("wavelength") == wl)
        & (pl.col("membrane") == membrane)
        & (pl.col("sidewall_roughness") == sw)
        & (pl.col("surface_roughness") == sr)
    )["intensity"].to_numpy()
    assert len(values) == (1 if rms == 0 else REALISATIONS), (material, wl, kind, rms, len(values))
    return values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0


def roughness_figure(df):
    materials = ["Ni", "Ni3Al", "W"]
    kinds = {"both": ("o", 0.08, "All"), "sidewall": ("x", -0.08, "Sidewall")}
    kinds["surface"] = ("s", 0.0, "Surface")
    fig, axes = panels("First-Order Diffraction Efficiency")
    for ax, wl in zip(axes, WAVELENGTHS):
        for m in materials:
            for kind, (marker, shift, _) in kinds.items():
                levels = np.arange(5.0)
                stats = np.array([rough_stats(df, m, wl, False, kind, r) for r in levels])
                mean, std = stats.T
                ax.errorbar(
                    levels + shift,
                    mean,
                    yerr=std / np.sqrt(REALISATIONS),  # standard error of the mean
                    fmt=marker,
                    capsize=5,
                    alpha=0.65,
                    color=colours[m],
                )
        ax.set_xlabel("Roughness [nm]")
    handles = [Line2D([], [], color=colours[m], lw=2, label=name(m)) for m in materials]
    handles += [
        Line2D([], [], color="0.3", ls="none", marker=marker, label=label)
        for marker, _, label in kinds.values()
    ]
    for ax in axes:
        ax.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.88))
    label_panels(axes)
    axes[0].set_ylim(0.035, 0.085)  # after the labels, which pad the limit
    fig.tight_layout()
    fig.savefig(OUT / "rcwa_roughness.pdf")
    fig.savefig(OUT / "rcwa_roughness.png", dpi=200)
    plt.close(fig)


def roughness_table(df) -> str:
    """LaTeX rows: efficiency [%] as mean and standard error over realisations."""
    rows = []
    for wl in WAVELENGTHS:
        for m in ["Ni", "Ni3Al", "W"]:
            material = rf"\ce{{{m}}}"
            smooth = rough_stats(df, m, wl, False, "both", 0)[0] * 100
            rows.append(rf"{wl} & {material} & 0 & \multicolumn{{3}}{{c}}{{\({smooth:.3f}\)}} \\")
            for rms in (2.0, 4.0):
                cells = []
                for kind in ("sidewall", "surface", "both"):
                    mean, std = rough_stats(df, m, wl, False, kind, rms)
                    error = std / np.sqrt(REALISATIONS)
                    cells.append(rf"\({mean * 100:.3f} \pm {error * 100:.3f}\)")
                rows.append(f" & & {rms:.0f} & " + " & ".join(cells) + r" \\")
    return "\n".join(rows) + "\n"


def summary(smooth, everything, rough) -> str:
    lines = []
    say = lines.append

    say("== Optical constants: delta, beta (n = 1 - delta + i beta) at 4.23, 6.7, 13.5 nm")
    for m in everything["material"].unique(maintain_order=True):
        row = [m]
        for wl in (4.23, 6.7, 13.5):
            n = get_optical_constants(m, wl)
            row += [f"{1 - n.real:.5f}", f"{n.imag:.5f}"]
        say(" ".join(row))
    n = get_optical_constants(SETTINGS.membrane_material, 4.23)
    say(f"Si3N4 4.23: {1 - n.real:.5f} {n.imag:.5f}")

    say("\n== All materials, h = 40, period 80: RCWA 4.23, 6.7 | analytic 4.23, 6.7 [%]")
    worst = 0.0
    for m in sorted(everything["material"].unique().to_list()):
        rcwa, scalar = [], []
        for wl in WAVELENGTHS:
            value = everything.filter((pl.col("material") == m) & (pl.col("wavelength") == wl))[
                "intensity"
            ].item()
            n = get_optical_constants(m, wl)
            # analytical_de expects delta + i beta
            analytic = analytical_de(wl, 40, complex(1 - n.real, n.imag))
            rcwa.append(value * 100)
            scalar.append(analytic * 100)
            worst = max(worst, abs(value / analytic - 1))
        say(f"{m} {rcwa[0]:.3f} {rcwa[1]:.3f} {scalar[0]:.3f} {scalar[1]:.3f}")
    say(f"largest |RCWA/analytic - 1| = {worst:.4f}")

    say("\n== Smooth, h = 40: freestanding 4.23, 6.7 | membrane 4.23, 6.7 | ratio")
    for m in smooth["material"].unique(maintain_order=True):
        v = [
            series(smooth, m, wl, mem, 40, 40)[1][0] for mem in (False, True) for wl in WAVELENGTHS
        ]
        say(f"{m} " + " ".join(f"{x:.5f}" for x in v) + f" {v[2] / v[0]:.4f} {v[3] / v[1]:.4f}")

    say("\n== Membrane/freestanding ratio over all materials and thicknesses")
    for wl in WAVELENGTHS:
        ratios = np.array(
            [
                series(smooth, m, wl, True, 20, 150)[1] / series(smooth, m, wl, False, 20, 150)[1]
                for m in smooth["material"].unique()
            ]
        )
        say(f"{wl}: min {ratios.min():.4f} max {ratios.max():.4f}")

    say("\n== Thickness above which Ni is no longer the best (freestanding)")
    others = [m for m in smooth["material"].unique(maintain_order=True) if m != "Ni"]
    for wl in WAVELENGTHS:
        h, ni = series(smooth, "Ni", wl, False, 20, 150)
        for m in others:
            above = h[series(smooth, m, wl, False, 20, 150)[1] > ni]
            if len(above):
                say(f"{wl}: {m} exceeds Ni at h = {above.min():.0f}..{above.max():.0f}")

    say("\n== Best thickness per material (freestanding, 20-150 nm)")
    for m in smooth["material"].unique(maintain_order=True):
        for wl in WAVELENGTHS:
            h, eta = series(smooth, m, wl, False, 20, 150)
            say(f"{m} {wl}: max {eta.max():.4f} at {h[eta.argmax()]:.0f} nm")

    say("\n== Roughness loss [%] (freestanding, mean, std over realisations, relative to smooth)")
    for wl in WAVELENGTHS:
        for m in rough["material"].unique(maintain_order=True):
            smooth_value = rough_stats(rough, m, wl, False, "both", 0)[0]
            for rms in (1.0, 2.0, 3.0, 4.0):
                row = [f"{wl} {m} {rms:.0f}"]
                for kind in ("sidewall", "surface", "both"):
                    mean, std = rough_stats(rough, m, wl, False, kind, rms)
                    row.append(
                        f"{kind} {(1 - mean / smooth_value) * 100:.2f} "
                        f"{std / smooth_value * 100:.2f}"
                    )
                say(" | ".join(row))

    say("\n== Dose table: 4.23 nm, membrane, both roughness")
    say("material rms irradiance[mJ/cm2/s] IRDS[s] diamond[min]")
    for m in ["Ni", "NiCr", "Ni3Al", "W", "HSQ"]:
        for rms in (0.0, 2.0, 4.0):
            mean, std = rough_stats(rough, m, 4.23, True, "both", rms)
            irradiance = ufloat(mean, std / np.sqrt(REALISATIONS)) * N_GRATINGS**2 * MASK_IRRADIANCE
            say(
                f"{m} {rms:.0f} {irradiance:.2u} {IRDS_DOSE / irradiance:.2u} "
                f"{DIAMOND_DOSE / irradiance / 60:.2u}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    smooth = pl.read_csv(DATA / "smooth.csv")
    everything = pl.read_csv(DATA / "all_materials.csv")
    rough = pl.read_csv(DATA / "roughness.csv")

    main_set = ["Ni", "Cu", "Ni3Al", "Fe", "W", "HSQ", "PMMA"]
    efficiency_figure(smooth, main_set, 20, 60, "MCN_Materials_DE1_aspect1_HPmats.pdf")
    efficiency_figure(smooth, main_set, 20, 150, "MCN_Materials_DE1_aspect1_HPtop5mats.pdf")
    membrane_figure(smooth)
    flux_figure(smooth)
    roughness_figure(rough)

    (OUT / "roughness_table_rows.tex").write_text(roughness_table(rough), encoding="utf-8")
    text = summary(smooth, everything, rough)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
