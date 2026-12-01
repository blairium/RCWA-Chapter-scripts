"""
Run every simulation reported in the thesis RCWA chapter.

    uv run python src/run_study.py

Writes data/rerun/{smooth,all_materials,roughness}.csv and settings.json.
"""

import os

# One BLAS thread per worker; must be set before numpy is imported.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import itertools  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
from dataclasses import asdict  # noqa: E402
from importlib.metadata import version  # noqa: E402

import polars as pl  # noqa: E402

from cross_section import SETTINGS, first_order_efficiency  # noqa: E402
from data import get_optical_constants  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "rerun"

WAVELENGTHS = [4.23, 6.7]
SWEEP_MATERIALS = ["Ni", "Cu", "Ni3Al", "Fe", "W", "NiCr", "HSQ", "PMMA"]
SWEEP_HEIGHTS = list(range(20, 151))
ALL_MATERIALS = (ROOT / "src" / "mcn_mat_list.txt").read_text().split() + ["Ni3Al", "PMMA"]
ROUGH_MATERIALS = ["Ni", "Ni3Al", "W", "NiCr", "HSQ"]
ROUGH_HEIGHT = 40
RMS = [1.0, 2.0, 3.0, 4.0]
REALISATIONS = 100

COLUMNS = [
    "material",
    "height",
    "wavelength",
    "membrane",
    "sidewall_roughness",
    "surface_roughness",
    "realisation",
]


def task(case: tuple) -> tuple:
    material, height, wavelength, membrane, sidewall, surface, realisation = case
    intensity = first_order_efficiency(
        material,
        wavelength,
        height,
        membrane=membrane,
        sidewall_rms=sidewall,
        surface_rms=surface,
        realisation=realisation,
    )
    return (*case, intensity)


def run(name: str, cases: list[tuple], pool) -> None:
    print(f"{name}: {len(cases)} simulations", flush=True)
    rows = pool.map(task, cases, chunksize=8)
    pl.DataFrame(rows, schema=[*COLUMNS, "intensity"], orient="row").write_csv(OUT / f"{name}.csv")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    smooth = [
        (m, float(h), w, mem, 0.0, 0.0, 0)
        for m, h, w, mem in itertools.product(
            SWEEP_MATERIALS, SWEEP_HEIGHTS, WAVELENGTHS, [False, True]
        )
    ]
    all_materials = [
        (m, float(ROUGH_HEIGHT), w, False, 0.0, 0.0, 0)
        for m, w in itertools.product(ALL_MATERIALS, WAVELENGTHS)
    ]
    # Sidewall only, surface only and both with equal RMS.
    levels = [(r, 0.0) for r in RMS] + [(0.0, r) for r in RMS] + [(r, r) for r in RMS]
    roughness = [
        (m, float(ROUGH_HEIGHT), w, mem, sw, sr, k)
        for m, w, mem, (sw, sr), k in itertools.product(
            ROUGH_MATERIALS, WAVELENGTHS, [False, True], levels, range(REALISATIONS)
        )
    ]
    # Smooth reference for each rough series, computed once.
    roughness += [
        (m, float(ROUGH_HEIGHT), w, mem, 0.0, 0.0, 0)
        for m, w, mem in itertools.product(ROUGH_MATERIALS, WAVELENGTHS, [False, True])
    ]

    with multiprocessing.Pool(processes=max(1, multiprocessing.cpu_count() - 1)) as pool:
        run("smooth", smooth, pool)
        run("all_materials", all_materials, pool)
        run("roughness", roughness, pool)

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    constants = {
        m: {str(w): [n.real, n.imag] for w in WAVELENGTHS for n in [get_optical_constants(m, w)]}
        for m in sorted({*ALL_MATERIALS, *SWEEP_MATERIALS, "Si3N4"})
    }
    (OUT / "settings.json").write_text(
        json.dumps(
            {
                "base_commit": commit,
                "settings": asdict(SETTINGS),
                "incidence": "normal",
                "polarisation": "TE (E parallel to the grating lines)",
                "period": "2 x grating thickness",
                "realisations": REALISATIONS,
                "rms_values_nm": RMS,
                "refractive_index_real_imag": constants,
                "versions": {p: version(p) for p in ("grcwa", "numpy", "periodictable")},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
