"""
Grating-height sweep for the two-grating EUV interference-lithography model.

Runs ``TwoGratingIL`` over a range of grating (absorber bar) heights and plots:

  1. NILS (Normalised Image Log-Slope) of the overlap-region aerial image vs
     grating height — the printability of the interference fringes.
  2. The ±1-order diffraction efficiency η±1 vs grating height — the intensity
     carried by each of the two overlapping first-order beams.

Only the absorber height changes across the sweep; the interference geometry
(diffraction angle θ₁ and the overlap depths) depends solely on wavelength and
period, so it is fixed for the whole sweep.

Run:  python src/run_grating_height.py
"""

from __future__ import annotations

import pathlib
import time

import numpy as np
import matplotlib.pyplot as plt

try:
    from .two_grating import TwoGratingIL, make_main_figure
except ImportError:  # allow running as a script
    from two_grating import TwoGratingIL, make_main_figure

dirpath: pathlib.Path = pathlib.Path(__file__).resolve().parent


def height_sweep(
    heights_nm: np.ndarray,
    *,
    period_nm: float = 50.0,
    gap_nm: float = 5_000.0,
    n_bars: int = 50,
    duty_cycle: float = 0.5,
    bar_material: str = "Ni",
    wavelength_nm: float = 13.5,
    polarization: str = "TE",
    optical_constants: str = "ocdb",
    n_z: int = 150,
    verbose: bool = True,
) -> dict:
    """
    Sweep the grating (bar) height and collect NILS and η±1 at each height.

    Parameters
    ----------
    heights_nm : sequence of grating heights (absorber bar thickness) [nm].
    All other keyword arguments are passed to ``TwoGratingIL`` and are held
    fixed across the sweep.

    Returns
    -------
    dict with keys:
      'height_nm' : np.ndarray of the input heights
      'nils'      : np.ndarray of overlap-region NILS
      'eta1'      : np.ndarray of ±1-order diffraction efficiency (per beam)
      'params'    : dict of the fixed simulation parameters
    """
    heights_nm = np.asarray(heights_nm, dtype=float)
    nils = np.zeros_like(heights_nm)
    eta1 = np.zeros_like(heights_nm)
    overlap = np.zeros_like(heights_nm)
    overlap_vs_inc = np.zeros_like(heights_nm)

    n = len(heights_nm)
    for i, h in enumerate(heights_nm):
        tg = TwoGratingIL(
            n_bars=n_bars,
            gap_nm=gap_nm,
            period_nm=period_nm,
            duty_cycle=duty_cycle,
            bar_thickness_nm=float(h),
            bar_material=bar_material,
            wavelength_nm=wavelength_nm,
            polarization=polarization,
            n_z=n_z,
            optical_constants=optical_constants,
        )
        tg.run(verbose=False)

        eff = tg.diffraction_efficiencies()
        eta1[i] = 0.5 * (eff.get(1, 0.0) + eff.get(-1, 0.0))
        nils[i] = tg.image_nils()
        # Peak intensity of the two overlapping ±1 beams (central overlap only,
        # excluding the zero-order beams at the grating positions).
        overlap[i] = tg.overlap_peak_intensity()
        # Same peak but relative to the incident beam before the grating.
        overlap_vs_inc[i] = tg.overlap_peak_vs_incident()

        if verbose:
            print(
                f"  [{i + 1:2d}/{n}]  height = {h:6.1f} nm   "
                f"η±1 = {eta1[i]:.4f}   overlap/inc = {overlap_vs_inc[i]:.4f}   "
                f"NILS = {nils[i]:.3f}"
            )

    params = dict(
        period_nm=period_nm,
        gap_nm=gap_nm,
        n_bars=n_bars,
        duty_cycle=duty_cycle,
        bar_material=bar_material,
        wavelength_nm=wavelength_nm,
        polarization=polarization,
        optical_constants=optical_constants,
    )
    return {
        "height_nm": heights_nm,
        "nils": nils,
        "eta1": eta1,
        "overlap": overlap,
        "overlap_vs_inc": overlap_vs_inc,
        "params": params,
    }


def plot_height_sweep(sweep: dict, save_path: str | pathlib.Path | None = None):
    """Two stacked panels: NILS vs height and η±1 vs height (shared x-axis)."""
    h = sweep["height_nm"]
    nils = sweep["nils"]
    eta1 = sweep["eta1"]
    p = sweep["params"]

    fig, (ax_n, ax_i) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, constrained_layout=True
    )

    # ── NILS vs height ────────────────────────────────────────────────────
    ax_n.plot(h, nils, "o-", color="#8B5CF6", lw=1.8, ms=5)
    ax_n.axhline(
        np.pi,
        color="gray",
        ls="--",
        lw=0.9,
        alpha=0.7,
        label=r"NILS = $\pi$",
    )
    ax_n.set_ylabel("NILS  (overlap region)")
    ax_n.set_ylim(0, None)
    ax_n.grid(alpha=0.25)
    ax_n.legend(fontsize=8, loc="lower right")
    # Present the contrast as NILS/π on a secondary axis (1.0 = ideal fringe).
    ax_n.secondary_yaxis(
        "right", functions=(lambda y: y / np.pi, lambda c: c * np.pi)
    ).set_ylabel("contrast = NILS/π")
    i_best = int(np.argmax(nils))
    ax_n.plot(h[i_best], nils[i_best], "o", color="#8B5CF6", ms=9, mfc="none", mew=1.6)
    ax_n.annotate(
        f"max NILS = {nils[i_best]:.2f} @ {h[i_best]:.0f} nm",
        xy=(h[i_best], nils[i_best]),
        xytext=(8, -100),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8,
        color="#6D28D9",
    )

    # ── Single-grating DE vs overlapping-beam intensity ───────────────────
    # Left axis: single-grating first-order diffraction efficiency η±1 (RCWA).
    # Right axis: peak intensity of the two overlapping ±1 beams (two-grating
    # ASM aerial image).  Comparing the two shows how the propagated overlap
    # tracks the underlying single-grating efficiency vs height.
    overlap = sweep["overlap"]
    # ax_e2 = ax_e.twinx()

    # (l1,) = ax_e.plot(
    #     h, eta1, "s-", color="#5B7DB1", lw=1.8, ms=5, label="single-grating DE  η±1"
    # )
    # (l2,) = ax_e2.plot(
    #     h,
    #     overlap,
    #     "^--",
    #     color="#E07B39",
    #     lw=1.8,
    #     ms=5,
    #     label="overlap peak intensity (ASM)",
    # )

    # ax_e.set_ylabel("single-grating DE  η±1", color="#5B7DB1")
    # ax_e.tick_params(axis="y", labelcolor="#5B7DB1")
    # ax_e2.set_ylabel("overlap peak intensity (norm.)", color="#E07B39")
    # ax_e2.tick_params(axis="y", labelcolor="#E07B39")
    # ax_e.set_ylim(0, None)
    # ax_e2.set_ylim(0, None)
    # ax_e.grid(alpha=0.25)

    i_opt = int(np.argmax(eta1))
    i_ov = int(np.argmax(overlap))
    # ax_e.axvline(h[i_opt], color="#5B7DB1", ls=":", lw=0.9, alpha=0.6)
    # ax_e.plot(h[i_opt], eta1[i_opt], "s", color="#5B7DB1", ms=9, mfc="none", mew=1.6)
    # ax_e2.plot(h[i_ov], overlap[i_ov], "^", color="#E07B39", ms=10, mfc="none", mew=1.6)
    # ax_e.legend(handles=[l1, l2], fontsize=8, loc="upper left")
    # ax_e.annotate(
    #     f"η±1 peaks @ {h[i_opt]:.0f} nm,  overlap peaks @ {h[i_ov]:.0f} nm",
    #     xy=(0.5, 0.02),
    #     xycoords="axes fraction",
    #     ha="center",
    #     va="bottom",
    #     fontsize=8,
    #     color="dimgray",
    # )

    # ── Overlap intensity relative to the incident beam ───────────────────
    # True intensity enhancement at the overlap, referenced to the unit
    # incident plane wave before the grating (so the grating's absorption loss
    # is retained — unlike the power-normalised curve above).
    ovr_inc = sweep["overlap_vs_inc"]
    ax_i.plot(
        h, ovr_inc, "D-", color="#2E8B57", lw=1.8, ms=5, label="overlap peak / incident"
    )
    # overlap/4 is the per-beam equivalent (two coherent beams give ≈4× a single
    # beam); it should track the single-grating η±1 if the overlap were an ideal
    # two-beam sum, so plotting both shows the higher-order excess.
    ax_i.plot(
        h,
        ovr_inc / 4.0,
        "s--",
        color="#E07B39",
        lw=1.5,
        ms=4,
        label="overlap / 4  (per beam)",
    )
    ax_i.plot(
        h, eta1, "o:", color="#5B7DB1", lw=1.5, ms=4, label="η±1  (single-grating DE)"
    )
    ax_i.set_ylabel("intensity / incident beam")
    ax_i.set_xlabel("Grating height  [nm]")
    ax_i.set_ylim(0, None)
    ax_i.grid(alpha=0.25)
    ax_i.legend(fontsize=8, loc="upper left")
    i_ri = int(np.argmax(ovr_inc))
    ax_i.plot(h[i_ri], ovr_inc[i_ri], "D", color="#2E8B57", ms=10, mfc="none", mew=1.6)
    ax_i.annotate(
        f"max = {ovr_inc[i_ri]:.3f}× incident @ {h[i_ri]:.0f} nm",
        xy=(h[i_ri], ovr_inc[i_ri]),
        xytext=(8, -50),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8,
        color="#2E8B57",
    )

    fig.suptitle(
        f"Two-grating EUV-IL height sweep (GRCWA)  |  "
        f"λ = {p['wavelength_nm']} nm  P = {p['period_nm']:.0f} nm  "
        f"{p['bar_material']}  DC = {p['duty_cycle']:.2f}\n"
        f"N = {p['n_bars']} bars  gap = {p['gap_nm'] / 1e3:.0f} µm  "
        f"n,k: {p['optical_constants']}",
        fontsize=11,
    )
    # (figure already uses constrained_layout; no tight_layout needed)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
    return fig


if __name__ == "__main__":
    # Windows consoles default to cp1252; the prints use Greek/± glyphs.
    import sys

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # All sweep outputs go into their own folder (one subfolder per wl×gap combo),
    # kept separate from the project's figures/ and data/ directories.
    out_root = dirpath.parent / "two_grating_sweeps"
    out_root.mkdir(exist_ok=True)

    heights_nm = np.arange(5.0, 200.0 + 1e-9, 5.0)
    period_nm = 80.0

    for wl in [4.23, 6.7]:
        for gap in [5e3, 10e3, 25e3, 50e3]:
            tag = f"wl{wl}_gap{int(gap / 1e3)}um"
            combo_dir = out_root / tag
            combo_dir.mkdir(exist_ok=True)
            print(f"\n=== {tag}  (period {period_nm:.0f} nm) ===")

            t0 = time.time()
            sweep = height_sweep(
                heights_nm, wavelength_nm=wl, period_nm=period_nm, gap_nm=gap
            )
            print(f"sweep done in {time.time() - t0:.1f} s")

            # Sweep summary plot + raw data.
            fig = plot_height_sweep(sweep, save_path=combo_dir / "height_sweep.png")
            plt.close(fig)
            np.savetxt(
                combo_dir / "height_sweep.csv",
                np.column_stack(
                    [
                        sweep["height_nm"],
                        sweep["nils"],
                        sweep["eta1"],
                        sweep["overlap"],
                        sweep["overlap_vs_inc"],
                    ]
                ),
                delimiter=",",
                header="height_nm,nils,eta_pm1,overlap_peak_intensity,overlap_vs_incident",
                comments="",
            )

            # Two-grating detail figures at the highest- and lowest-NILS heights.
            h = sweep["height_nm"]
            nils = sweep["nils"]
            p = sweep["params"]
            for label, idx in (
                ("maxNILS", int(np.argmax(nils))),
                ("minNILS", int(np.argmin(nils))),
            ):
                height = float(h[idx])
                tg = TwoGratingIL(
                    n_bars=p["n_bars"],
                    gap_nm=p["gap_nm"],
                    period_nm=p["period_nm"],
                    duty_cycle=p["duty_cycle"],
                    bar_thickness_nm=height,
                    bar_material=p["bar_material"],
                    wavelength_nm=p["wavelength_nm"],
                    polarization=p["polarization"],
                    optical_constants=p["optical_constants"],
                )
                tg.run(verbose=False)
                f2 = make_main_figure(
                    tg,
                    save_path=combo_dir / f"two_grating_{label}_h{height:.0f}nm.png",
                )
                plt.close(f2)
                print(f"  {label}: height {height:.0f} nm  (NILS {nils[idx]:.3f})")

    print(f"\nAll outputs saved under {out_root}")
