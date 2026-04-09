import polars as pl
from pathlib import Path
from tools import analytical_de
from data import get_optical_constants
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"text.usetex": False})


def delta_beta(compound: str, wavelength: float):
    return 1 - get_optical_constants(compound, wavelength)


print(delta_beta("Ni", 6.7))

t = 40
file = Path("./data/2026-03-17_simulation_results.csv")
df = pl.read_csv(file)
df = df.filter(
    (pl.col("height") == t) & (pl.col("period") == t) & (pl.col("roughness") == 0)
)


# file = Path('./data/2026-03-26_simulation_results_0.csv')

# df = pl.read_csv(file)
# df = df.filter((pl.col('height') == 41) & (pl.col('period') == 0) &(pl.col('sidewall_roughness') == 0) &(pl.col('surface_roughness') == 0))
print(df)

fig, ax = plt.subplots(1, 2)
print(
    "Material & DE (4.23 nm) & DE (6.7 nm) & Analytic DE (4.23 nm) & Analytic DE (6.7 nm)"
)
for mat in df["material"].unique().sort():
    print(
        f"{r'\ce{'}{mat}{r'}'}    &   {df.filter((pl.col('material') == mat) & (pl.col('wavelength') == 4.23))['intensity'].to_numpy()[0] * 100:.2} &   {df.filter((pl.col('material') == mat) & (pl.col('wavelength') == 6.7))['intensity'].to_numpy()[0] * 100:.2g} & {analytical_de(4.23, t, delta_beta(mat, 4.23)) * 100:.2g} & {analytical_de(6.7, t, delta_beta(mat, 6.7)) * 100:.2g}{r'\\'}"
    )
    print(
        f"delta/beta of {mat} is {np.abs(np.imag(delta_beta(mat, 4.23)) / np.real(delta_beta(mat, 4.23))):.2f} at 4.23 nm and {np.abs(np.imag(delta_beta(mat, 6.7)) / np.real(delta_beta(mat, 6.7))):.2g} at 6.7nm"
    )

    delta, beta = (
        np.abs(np.real(delta_beta(mat, 4.23))),
        np.abs(np.imag(delta_beta(mat, 4.23))),
    )
    phi = 2 * np.pi * delta * 40 / 4.23
    ax[0].scatter(
        np.cos(delta),
        df.filter((pl.col("material") == mat) & (pl.col("wavelength") == 4.23))[
            "intensity"
        ].to_numpy()[0]
        * 100,
    )
    ax[1].scatter(
        1 / np.exp(beta),
        df.filter((pl.col("material") == mat) & (pl.col("wavelength") == 4.23))[
            "intensity"
        ].to_numpy()[0]
        * 100,
    )
    print(np.exp(-(4 * np.pi * beta * 40) / 4.23))

plt.show()
