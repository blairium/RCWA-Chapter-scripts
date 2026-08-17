import os

# Prevent severe CPU thrashing caused by nested threading between multiprocessing and BLAS/LAPACK.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import itertools
import inspect
import multiprocessing
import pathlib
import time
from typing import NamedTuple
from datetime import datetime, timedelta
import numpy as np
import polars as pl

try:
    from .data import materials
    from .RCWA import calculate_first_order_transmission
except ImportError:
    from data import materials
    from RCWA import calculate_first_order_transmission

from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.pretty import pprint

# Define the root directory
dirpath: pathlib.Path = pathlib.Path(__file__).resolve().parent


class SimulationParams(NamedTuple):
    """Parameters for a single simulation run."""

    material: str
    height: float
    sidewall_roughness: float
    surface_roughness: float
    wavelength: float
    period: float | None = None
    membrane: str | None = None
    m_height: float | None = None
    correlation_length: float = 100.0


def simulation_task(
    params: SimulationParams,
) -> tuple[
    str,
    float,
    float,
    float,
    float,
    float | None,
    str | None,
    float | None,
    float,
    float,
]:
    """
    Worker function to run a single simulation.

    Args:
        params (SimulationParams): The parameters for the simulation.

    Returns
    -------
        tuple: (material, height, sidewall_roughness, surface_roughness, wavelength, period, membrane, m_height, correlation_length, intensity)
    """
    intensity = 0
    retries = 0
    while intensity == 0 and retries < 5:
        intensity = calculate_first_order_transmission(
            height=params.height,
            mat=params.material,
            sidewall_roughness=params.sidewall_roughness,
            surface_roughness=params.surface_roughness,
            wavelength=params.wavelength,
            period=params.period,
            membrane=params.membrane,
            m_height=params.m_height,
            correlation_length=params.correlation_length,
            # Default values for other parameters are used here.
            # If needed, these could be added to SimulationParams.
        )
        if intensity == 0:
            print(
                f"Material; {params.material}, sidewall roughness: {params.sidewall_roughness}, surface roughness: {params.surface_roughness} for wavelegnth: {params.wavelength} gives an intensity of zero! Retry {retries}"
            )
            retries += 1

    return (
        params.material,
        params.height,
        params.sidewall_roughness,
        params.surface_roughness,
        params.wavelength,
        params.period,
        params.membrane,
        params.m_height,
        params.correlation_length,
        intensity,
    )


def run_simulations(
    heights: np.ndarray,
    materials: list[str],
    sidewall_roughness_values: np.ndarray,
    surface_roughness_values: np.ndarray,
    wavelengths: np.ndarray,
    periods: np.ndarray,
    membrane: list | np.ndarray,
    m_height: np.ndarray,
    correlation_lengths: np.ndarray,
    num_processes: int = 4,
    num_repeats: int = 1,
) -> pl.DataFrame:
    """
    Run RCWA simulations for all combinations of the provided parameters.

    Args:
        heights (np.ndarray): Array of grating heights (nm).
        materials (list[str]): List of material strings.
        sidewall_roughness_values (np.ndarray): Array of sidewall roughness values (nm RMS).
        surface_roughness_values (np.ndarray): Array of surface roughness values (nm RMS).
        wavelengths (np.ndarray): Array of wavelengths (nm).
        periods (np.ndarray): Array of grating periods (nm).
        membrane (list | np.ndarray): List or array of membranes.
        m_height (np.ndarray): Array of membrane heights.
        num_processes (int, optional): Number of parallel processes to use. Defaults to 4.
        num_repeats (int, optional): Number of repeats for each combination. Defaults to 1.

    Returns
    -------
        pl.DataFrame: DataFrame containing the results with columns:
                      'material', 'height', 'sidewall_roughness', 'surface_roughness', 'wavelength', 'period', 'membrane', 'm_height', 'intensity'.
    """
    # specific progress bar columns

    progress = Progress(
        TextColumn("[progress.description]{task.description}"),
        SpinnerColumn(spinner_name="monkey", finished_text="Calculations Complete 🚀"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        expand=True,
    )

    # Generate all combinations of parameters
    # itertools.product returns an iterator, but we need the total length for the progress bar
    # so we convert to a list or calculate the length.
    # Calculating length is cheaper than storing a huge list if it's very large,
    # but for typical simulation parameters, a list is fine.

    base_combinations = [
        SimulationParams(*args)
        for args in itertools.product(
            materials,
            heights,
            sidewall_roughness_values,
            surface_roughness_values,
            wavelengths,
            periods,
            membrane,
            m_height,
            correlation_lengths,
        )
    ]

    combinations = []
    for params in base_combinations:
        for _ in range(num_repeats):
            combinations.append(params)

    total_sims = len(combinations)
    pprint(f"Starting {total_sims} simulations...")

    results: list[
        tuple[str, float, float, float, float, float, str, float, float, float]
    ] = []

    with progress:
        task_id = progress.add_task(
            "[green]Processing Simulations...", total=total_sims
        )

        # Use multiprocessing Pool
        with multiprocessing.Pool(processes=num_processes) as pool:
            # imap allows us to process results as they complete and update the progress bar
            # chunksize can be tuned for performance
            for result in pool.imap(simulation_task, combinations, chunksize=10):
                results.append(result)
                progress.advance(task_id)

    # Create DataFrame
    df = pl.DataFrame(
        results,
        schema=pl.Schema(
            {
                "material": pl.String(),
                "height": pl.Float64(),
                "sidewall_roughness": pl.Float64(),
                "surface_roughness": pl.Float64(),
                "wavelength": pl.Float64(),
                "period": pl.Float64(),
                "membrane": pl.String(),
                "m_height": pl.Float64(),
                "correlation_length": pl.Float64(),
                "intensity": pl.Float64(),
            }
        ),
        orient="row",
    )

    return df


if __name__ == "__main__":
    start_time = time.time()
    today = datetime.today().strftime("%Y-%m-%d")

    # # Test parms
    # heights = np.arange(5, 100, 50)
    # sidewall_roughness_values = np.arange(0, 5, 6)
    # wavelengths = np.array([4.23])
    # periods = np.arange(40, 41, 40)

    # Define parameter ranges for the simulation
    heights = np.array([40])  # np.arange(5, 150, 2)
    sidewall_roughness_values = np.array([0, 4])  # np.arange(0, 5.1, 1)
    surface_roughness_values = np.array([0, 4])  # np.arange(0, 5.1, 1)
    wavelengths = np.array(
        [4.23, 6.7]
    )  # np.arange(4, 8.1, .1)  # np.array([4.23, 6.7])  # , 6.7])
    # periods = np.arange(40, 81, 20)
    membrane = np.array([0])
    m_height = np.array([0])
    periods = np.array([0])
    correlation_lengths = np.array([10, 50, 100, 200])
    materials = ["Ni"]  # ["NiCr", "Ni", "W"]  # , "SiO2", "C5H8O2"]
    num_repeats = 1  # 25

    pprint(f"{multiprocessing.cpu_count()} processors available")
    pprint("Running simulations with:")
    pprint(f"{len(materials)}: Materials")
    pprint(f"Heights: {heights}")
    pprint(f"sidewall_roughness: {sidewall_roughness_values}")
    pprint(f"surface_roughness_values: {surface_roughness_values}")
    pprint(f"Wavelengths: {wavelengths}")
    pprint(f"Periods: {periods}")
    pprint(f"Correlation Lengths: {correlation_lengths}")
    print(f"Repeats: {num_repeats}")

    df = run_simulations(
        heights=heights,
        materials=materials,
        sidewall_roughness_values=sidewall_roughness_values,
        surface_roughness_values=surface_roughness_values,
        wavelengths=wavelengths,
        periods=periods,
        membrane=membrane,
        m_height=m_height,
        correlation_lengths=correlation_lengths,
        num_processes=6,  # multiprocessing.cpu_count(),
        num_repeats=num_repeats,
    )

    # Ensure data directory exists
    data_dir = dirpath.parent / "data"
    data_dir.mkdir(exist_ok=True)

    output_path = (
        data_dir
        / f"{today}_simulation_results{f'_{membrane[0]}_membrane' if membrane != 0 else ''}_0.csv"
    )

    i = 1
    while output_path.exists() is True:
        output_path = (
            data_dir
            / f"{today}_simulation_results{f'_{membrane[0]}_membrane' if membrane != 0 else ''}_{i}.csv"
        )
        i += 1

    df.write_csv(output_path)
    pprint(f"Results saved to {output_path}")
    pprint(f"Total execution time: {timedelta(seconds=(time.time() - start_time))}")
