# grcwa-compare-materials

This project compares the first-order transmitted diffraction efficiency of various materials for binary gratings. It uses Rigorous Coupled-Wave Analysis (RCWA) via the `grcwa` package to simulate the optical properties of different materials with applied sidewall and surface roughness.

## Project Structure

- `src/RCWA.py`: Core simulation logic using `grcwa`. Includes `calculate_first_order_transmission`.
- `src/Roughness.py`: Functions to apply correlated noise for sidewall and surface roughness on the permittivity grid.
- `src/data.py`: Handles fetching of optical constants and material densities, primarily using `periodictable`.
- `src/plotting.py`: Various functions to visualize the simulation results from CSV files.
- `src/run.py`: The main script to run batch simulations in parallel using `multiprocessing`.
- `data/`: Directory where the simulation results are saved.
- `figures/`: Directory where the generated plots are saved.

## Setup

This project uses `uv` for dependency management. Ensure you have Python >= 3.13 installed.

```bash
uv sync
```

Dependencies include `grcwa`, `matplotlib`, `polars`, `periodictable`, `scipy`, `scikit-image`, `rich`, and `thesistools`.

## Running Simulations

The `src/run.py` script executes batch simulations across a range of parameters (heights, roughness values, wavelengths, periods, and materials). It utilizes Python's `multiprocessing` to parallelize the tasks.

To run the simulations:

```bash
python src/run.py
```

Results are saved as CSV files in the `data/` directory. You can adjust the simulation parameters at the bottom of `src/run.py`.

## Plotting Results

The `src/plotting.py` script provides several functions to plot the simulation data. For example, to plot simulation results for specific materials:

```bash
python src/plotting.py
```

Check the bottom of `src/plotting.py` to uncomment and use the specific plotting functions based on the data generated.
