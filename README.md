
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

## Suggested Improvements

- **Performance Optimization**: `apply_roughness` in `Roughness.py` creates a dense 2D grid `epgrid` and fills it pixel by pixel in a Python loop. Vectorizing these operations using `numpy` slicing or advanced indexing would significantly speed up grid generation.
- **Robustness**: In `generate_correlated_noise`, there is a check for `correlation_length <= 0`, but later the correlation length is used in `np.arange(-correlation_length, correlation_length)`. If `correlation_length` is a float, it should be explicitly handled or cast to an integer to avoid issues with `np.arange` step sizes.
- **Code Quality**: Ensure consistent use of type hints, particularly in complex return types or data structures. Use modern Python typing features (e.g., `list[str]`, `tuple[...]`) consistently.
- **Testing**: Add unit tests, particularly for the roughness generation functions to ensure that the statistical properties (RMS, correlation length) match expected outcomes.
- **Simulation Validation**: Expand the `membrane` support in `RCWA.py`. Currently, it's a mix of string and int type hints and is somewhat brittle (e.g., handling membrane optical constants if `membrane == 0`).
- **Data Handling**: The hardcoded paths and date formats in `run.py` and `plotting.py` could be parameterized using `argparse` or a configuration file (like `yaml` or `toml`) for better usability without editing the source code.
=======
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

## Suggested Improvements

- **Performance Optimization**: `apply_roughness` in `Roughness.py` creates a dense 2D grid `epgrid` and fills it pixel by pixel in a Python loop. Vectorizing these operations using `numpy` slicing or advanced indexing would significantly speed up grid generation.
- **Robustness**: In `generate_correlated_noise`, there is a check for `correlation_length <= 0`, but later the correlation length is used in `np.arange(-correlation_length, correlation_length)`. If `correlation_length` is a float, it should be explicitly handled or cast to an integer to avoid issues with `np.arange` step sizes.
- **Code Quality**: Ensure consistent use of type hints, particularly in complex return types or data structures. Use modern Python typing features (e.g., `list[str]`, `tuple[...]`) consistently.
- **Testing**: Add unit tests, particularly for the roughness generation functions to ensure that the statistical properties (RMS, correlation length) match expected outcomes.
- **Simulation Validation**: Expand the `membrane` support in `RCWA.py`. Currently, it's a mix of string and int type hints and is somewhat brittle (e.g., handling membrane optical constants if `membrane == 0`).
- **Data Handling**: The hardcoded paths and date formats in `run.py` and `plotting.py` could be parameterized using `argparse` or a configuration file (like `yaml` or `toml`) for better usability without editing the source code.
