from plotting import get_params
import polars as pl
from pathlib import Path

# file = Path('./data/2026-03-17_simulation_results.csv')
file = Path('./data/2026-03-26_simulation_results_0.csv')

df = pl.read_csv(file)
df = df.filter((pl.col('height') == 41) & (pl.col('period') == 0) &(pl.col('sidewall_roughness') == 0) &(pl.col('surface_roughness') == 0))
print(df)

for mat in df['material'].unique().sort():
    print(f'{r'\ce{'}{mat}{r'}'}    &   {df.filter((pl.col('material') == mat) & (pl.col('wavelength') == 4.23))['intensity'].to_numpy()[0]*100:.2} &   {df.filter((pl.col('material') == mat) & (pl.col('wavelength') == 6.7))['intensity'].to_numpy()[0]*100:.2}  {r'\\'}')