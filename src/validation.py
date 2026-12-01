"""
Validate the RCWA model against thin-grating (scalar) theory.

    uv run python src/validation.py

Writes figures/rerun/rcwa_validation.pdf and validation.txt. All gratings are
freestanding, with a duty cycle of 0.5, at normal incidence. The exception is the
last check, TM against TE, which covers every ideal (smooth) geometry of the
thesis study, with and without the membrane.
"""

import os

# One BLAS thread per worker; must be set before numpy is imported.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import itertools  # noqa: E402
import multiprocessing  # noqa: E402
import pathlib  # noqa: E402
from dataclasses import replace  # noqa: E402

import grcwa  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402
from thesistools.plotting import add_subfig_label, panel_labeller  # noqa: E402

from cross_section import SETTINGS, first_order_efficiency, line_profile, permittivity  # noqa: E402
from data import get_optical_constants  # noqa: E402
from plotting import colours  # noqa: E402  (also applies the thesis plot style)
from run_study import ALL_MATERIALS, SWEEP_HEIGHTS, SWEEP_MATERIALS  # noqa: E402
from tools import analytical_de  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "figures" / "rerun"

WAVELENGTHS = [4.23, 6.7]
MATERIALS = ["Ni", "W"]
PERIOD = 80.0
HEIGHT = 40.0
THICKNESSES = [5, 10, 20, 30, 40, 60, 80, 120, 160, 240, 320]
PERIODS = [20, 30, 40, 60, 80, 120, 160, 320, 640]


def solve(eps, wavelength, height, period=PERIOD, n_orders=SETTINGS.n_orders, tm=False):
    """+1 transmitted efficiency and the summed efficiency of every order, R + T."""
    profile = line_profile(height, period)
    grcwa.set_backend("numpy")
    obj = grcwa.obj(
        n_orders, [period, 0], [0, period * 1e-4], 1.0 / wavelength, 0.0, 0.0, verbose=0
    )
    obj.Add_LayerUniform(0, 1.0)
    obj.Add_LayerGrid(height, SETTINGS.nx, 1)
    obj.Add_LayerUniform(0, 1.0)
    obj.Init_Setup()
    assert np.all(obj.G[:, 1] == 0), "truncation includes y harmonics"
    obj.GridLayer_geteps((1.0 + profile.fill[0] * (eps - 1.0)).ravel())
    obj.MakeExcitationPlanewave(int(tm), 0, int(not tm), 0, order=0)
    reflected, transmitted = obj.RT_Solve(byorder=1)
    first = np.flatnonzero((obj.G[:, 0] == 1) & (obj.G[:, 1] == 0))[0]
    return float(np.real(transmitted[first])), float(np.real(reflected.sum() + transmitted.sum()))


def scalar(material, wavelength, height, lossless=False):
    n = get_optical_constants(material, wavelength)
    return analytical_de(wavelength, height, complex(1 - n.real, 0 if lossless else n.imag))


def rcwa(material, wavelength, height, **kwargs):
    return solve(permittivity(material, wavelength), wavelength, height, **kwargs)[0]


def q_parameter(wavelength, height, period):
    """Klein-Cook parameter with a mean refractive index of 1."""
    return 2 * np.pi * wavelength * height / period**2


def tm_case(case: tuple) -> tuple:
    """TE and TM efficiency of one ideal geometry of the study (period = 2 x height)."""
    material, wavelength, height, membrane = case
    te, tm = (
        first_order_efficiency(material, wavelength, height, membrane=membrane, tm=polarisation)
        for polarisation in (False, True)
    )
    return (*case, te, tm)


def tm_survey(say) -> None:
    """TM against TE for every material and ideal geometry simulated in the thesis."""
    smooth_40 = [(m, wl, HEIGHT, False) for m, wl in itertools.product(ALL_MATERIALS, WAVELENGTHS)]
    sweep = [
        (m, wl, float(h), mem)
        for m, wl, h, mem in itertools.product(
            SWEEP_MATERIALS, WAVELENGTHS, SWEEP_HEIGHTS, [False, True]
        )
    ]
    with multiprocessing.Pool(processes=max(1, multiprocessing.cpu_count() - 1)) as pool:
        results = {
            "all materials, h = 40": pool.map(tm_case, smooth_40, chunksize=4),
            "sweep, h = 20 to 150": pool.map(tm_case, sweep, chunksize=16),
        }
    heights = results["sweep, h = 20 to 150"]
    results["sweep, h = 20 to 39"] = [r for r in heights if r[2] < 40]
    results["sweep, h = 40 to 150"] = [r for r in heights if r[2] >= 40]

    say("\n== (f) TM/TE - 1 [%] over the thesis geometries: cases, min, max, worst case")
    for label, rows in results.items():
        difference = np.array([(r[-1] / r[-2] - 1) * 100 for r in rows])
        worst = rows[int(np.argmax(np.abs(difference)))][:4]
        say(f"{label}: {len(rows)} {difference.min():+.3f} {difference.max():+.3f} {worst}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    say = lines.append

    # The solver here must reproduce the model used for the thesis results.
    for m in MATERIALS:
        for wl in WAVELENGTHS:
            assert np.isclose(rcwa(m, wl, HEIGHT), first_order_efficiency(m, wl, HEIGHT), rtol=1e-9)

    say("== (a) thickness sweep at period 80 nm: material wl t Q rcwa[%] scalar[%] rcwa/scalar")
    thickness = {}
    for m in MATERIALS:
        for wl in WAVELENGTHS:
            values = [(t, rcwa(m, wl, t), scalar(m, wl, t)) for t in THICKNESSES]
            thickness[m, wl] = np.array(values)
            for t, eta_rcwa, eta_thin in values:
                q = q_parameter(wl, t, PERIOD)
                say(
                    f"{m} {wl} {t} {q:.3f} {eta_rcwa * 100:.4f} {eta_thin * 100:.4f} {eta_rcwa / eta_thin:.4f}"
                )

    say("\n== (b) period sweep at t = 40 nm: material wl period Q rcwa[%] scalar[%] rcwa/scalar")
    periods = {}
    for m in MATERIALS:
        for wl in WAVELENGTHS:
            values = [(p, rcwa(m, wl, HEIGHT, period=p), scalar(m, wl, HEIGHT)) for p in PERIODS]
            periods[m, wl] = np.array(values)
            for p, eta_rcwa, eta_thin in values:
                q = q_parameter(wl, HEIGHT, p)
                say(
                    f"{m} {wl} {p} {q:.3f} {eta_rcwa * 100:.4f} {eta_thin * 100:.4f} {eta_rcwa / eta_thin:.4f}"
                )

    say("\n== (c) convergence, ideal gratings, P = 80, t = 40: change from 61 orders [%]")
    for m in MATERIALS:
        for wl in WAVELENGTHS:
            reference = rcwa(m, wl, HEIGHT, n_orders=61)
            row = [
                f"{n}: {(rcwa(m, wl, HEIGHT, n_orders=n) / reference - 1) * 100:+.4f}"
                for n in (11, 21, 41)
            ]
            say(f"{m} {wl} " + " | ".join(row))

    say("\n== (c) convergence, rough Ni, 4 nm sidewall and surface, 10 realisations")
    fine = replace(SETTINGS, n_orders=61, nx=1024, dz=0.25)
    for wl in WAVELENGTHS:
        values = np.array(
            [
                [
                    first_order_efficiency(
                        "Ni",
                        wl,
                        HEIGHT,
                        sidewall_rms=4,
                        surface_rms=4,
                        realisation=k,
                        settings=settings,
                    )
                    for settings in (SETTINGS, fine)
                ]
                for k in range(10)
            ]
        )
        difference = np.abs(values[:, 0] / values[:, 1] - 1) * 100
        mean = (values[:, 0].mean() / values[:, 1].mean() - 1) * 100
        say(f"{wl}: largest per-profile change {difference.max():.4f} %, of mean {mean:+.4f} %")

    say("\n== (d) lossless (beta = 0), P = 80, t = 40: rcwa[%] scalar[%] rcwa/scalar, R+T")
    for m in MATERIALS:
        for wl in WAVELENGTHS:
            eps = complex(get_optical_constants(m, wl).real ** 2)
            first, total = solve(eps, wl, HEIGHT)
            eta_thin = scalar(m, wl, HEIGHT, lossless=True)
            ratio = first / eta_thin
            say(f"{m} {wl} {first * 100:.4f} {eta_thin * 100:.4f} {ratio:.5f} {total:.8f}")

    say("\n== (e) TM against TE, P = 80, t = 40: TM/TE - 1 [%] at 21, 41, 61 orders")
    for m in MATERIALS:
        for wl in WAVELENGTHS:
            row = []
            for n in (21, 41, 61):
                te = rcwa(m, wl, HEIGHT, n_orders=n)
                tm = rcwa(m, wl, HEIGHT, n_orders=n, tm=True)
                row.append(f"{(tm / te - 1) * 100:+.3f}")
            say(f"{m} {wl} " + " ".join(row))

    tm_survey(say)

    figure(thickness, periods)
    text = "\n".join(lines) + "\n"
    (OUT / "validation.txt").write_text(text, encoding="utf-8")
    print(text)


def figure(thickness, periods) -> None:
    """
    Efficiency and RCWA / thin-grating ratio, against thickness (at the target
    period) and against period (at the target thickness). Columns are wavelengths.
    """
    fig, axes = plt.subplots(4, 2, figsize=(6.04, 8.4), sharey="row")
    for column, wl in enumerate(WAVELENGTHS):
        eta_t, ratio_t, eta_p, ratio_p = axes[:, column]
        for m in MATERIALS:
            style = {"color": colours[m]}
            t, eta_rcwa, eta_thin = thickness[m, wl].T
            fine_t = np.linspace(t.min(), t.max(), 300)
            eta_t.plot(fine_t, [scalar(m, wl, x) for x in fine_t], lw=1.2, **style)
            eta_t.plot(t, eta_rcwa, "o", mfc="none", ms=4, **style)
            ratio_t.plot(t, eta_rcwa / eta_thin, "o-", ms=4, lw=1, **style)

            p, eta_rcwa, eta_thin = periods[m, wl].T
            eta_p.plot(p, eta_thin, lw=1.2, **style)  # independent of period
            eta_p.plot(p, eta_rcwa, "o", mfc="none", ms=4, **style)
            ratio_p.plot(p, eta_rcwa / eta_thin, "o-", ms=4, lw=1, **style)

        for ax in (eta_t, ratio_t):
            ax.axvline(HEIGHT, color="0.6", lw=0.8, ls=":")
            ax.set_xlabel("Grating Thickness [nm]")
        for ax in (eta_p, ratio_p):
            ax.axvline(PERIOD, color="0.6", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_xticks([20, 40, 80, 160, 320, 640])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("Grating Period [nm]")
        for ax in (ratio_t, ratio_p):
            ax.axhline(1, color="0.6", lw=0.8, ls="--")

    for row, label in zip(axes, ["Efficiency", "Ratio"] * 2):
        row[0].set_ylabel("First-Order Efficiency" if label == "Efficiency" else "RCWA / Thin")
    # Headroom in the period panels so the legends clear the data.
    axes[2][0].set_ylim(0, 0.105)

    materials = [Line2D([], [], color=colours[m], lw=2, label=m) for m in MATERIALS]
    methods = [
        Line2D([], [], color="0.3", ls="none", marker="o", mfc="none", label="RCWA"),
        Line2D([], [], color="0.3", lw=1.2, label="Thin grating"),
    ]
    target = [Line2D([], [], color="0.6", lw=0.8, ls=":", label="Target")]
    for ax in axes[0]:
        ax.legend(handles=materials + methods + target, loc="lower right", ncol=2)
    for ax in axes[2]:
        ax.legend(
            handles=materials + methods + target,
            loc="upper right",
            ncol=2,
            bbox_to_anchor=(1, 0.84),
        )
    for ax in axes[1]:
        ax.legend(handles=materials + target, loc="center right")
    for ax in axes[3]:
        ax.legend(handles=materials + target, loc="lower right")

    labeller = panel_labeller()
    for row in axes:
        for ax, wl in zip(row, WAVELENGTHS):
            add_subfig_label(ax, labeller.next())
            add_subfig_label(ax, rf"$\lambda=${wl} nm", align="right", brackets=False)
    fig.tight_layout()
    fig.savefig(OUT / "rcwa_validation.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
