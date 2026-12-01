# grcwa-compare-materials

Compares the first-order transmitted diffraction efficiency of candidate materials
for binary gratings used in soft x-ray interference lithography. It uses rigorous
coupled-wave analysis (RCWA) through the `grcwa` package, for smooth gratings and
for gratings with sidewall and surface roughness.

See [RCWA_RERUN.md](RCWA_RERUN.md) for the model and how it differs from earlier
results.

## Setup

This project uses `uv` for dependency management and needs Python 3.13 or later.

```bash
uv sync
```

The figures are typeset with LaTeX (`text.usetex`), so a LaTeX installation is
also needed to plot them. The plot style comes from
[`thesistools`](https://github.com/blairium/thesistools).

## Running the study

```bash
uv run python src/run_study.py      # simulations; about 30 min on 8 cores
uv run python src/make_outputs.py   # figures, table rows, and quoted numbers
uv run python src/validation.py     # check against thin-grating theory
```

`run_study.py` writes `smooth.csv`, `all_materials.csv`, `roughness.csv`, and
`settings.json` to `data/rerun/`. `make_outputs.py` reads them and writes to
`figures/rerun/`. Both folders are ignored by git. The roughness profiles use a
fixed random seed.

## Validation

`validation.py` compares the model with the thin-grating (analytical) efficiency
for smooth, freestanding Ni and W gratings over ranges of thickness and period,
and runs lossless and harmonic-convergence tests. It also compares TM with TE
efficiency for every ideal (smooth) geometry of the study, with and without the
membrane. It takes the list of cases from `run_study.py` but needs none of its
results, and writes `rcwa_validation.pdf` and `validation.txt` to
`figures/rerun/`.

## Project structure

- `src/cross_section.py`: the RCWA model of the grating cross-section, including
  the rough profiles and the membrane.
- `src/run_study.py`: defines the cases and runs them in parallel.
- `src/make_outputs.py`: turns the results into the thesis figures and numbers.
- `src/validation.py`: validation against thin-grating theory.
- `src/data.py`: optical constants and material densities.
- `src/tools.py`: thin-grating (analytical) efficiency and dose calculations.
- `src/plotting.py`: shared plot style and colours.
- `src/mcn_mat_list.txt`: candidate materials.

`src/4-grating-power.py`, `src/plot_roughness_figs.py`, and the `__main__` block of
`src/plotting.py` belong to an earlier model and are not used by the study above.
