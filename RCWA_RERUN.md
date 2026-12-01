# RCWA re-run (x-z cross-section model)

Produces every simulated number and figure in the thesis RCWA chapter.

```sh
uv run python src/run_study.py        # about 30 min on 8 cores; writes data/rerun/
uv run python src/make_outputs.py     # figures/rerun/*.pdf and summary.txt
uv run python src/validation.py       # thin-grating validation figure and numbers
```

`data/` is ignored by git. `data/rerun/settings.json` records the settings, seed,
package versions and optical constants of the run. Back up `data/rerun/`.

## Model

- 1D grating, invariant along the lines (y); 21 orders, normal incidence, TE.
- Period = 2 x thickness, duty cycle 0.5.
- Membrane: uniform 50 nm Si3N4 (3.18 g/cm^3) on the exit side.
- Rough gratings: sidewalls x_L(z), x_R(z) and top surface h(x), autocorrelation
  exp(-(d/10 nm)^2), sliced into 0.5 nm layers, 100 realisations with a fixed seed.
- HSQ is modelled as a cured mask: SiO2 at 2.2 g/cm^3.
- Fringe irradiance is eta x n^2 x mask irradiance for n gratings.

## Changes from the earlier results

- Roughness previously varied along the lines (x-y grid), with a correlation
  length fixed in pixels.
- The grating-number factor was previously n^3.
- The analytical efficiencies previously had the sign of beta reversed.
- Membrane losses in the dose table now come from RCWA, not a separate xraydb
  transmission.

## Superseded

`src/4-grating-power.py`, `src/plot_roughness_figs.py` and the `__main__` blocks of
`src/plotting.py` read the July 2026 data and should not be used for the thesis.
