## text/CH-RCWA.tex

Tables:
- `tables/CH4/contributions-to-min-feature-size.tex`
- `tables/CH4/mat-specific-challenges.tex`
- `tables/CH4/summary-of-challenges.tex`
- `tables/CH4/material-considerations.tex`
- `tables/CH4/mcn-materials.tex`
- `tables/CH4/roughess-intensity.tex`
- `tables/CH4/dose-rate-table.tex`

Graphics — generating script paths are relative to
`C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Experimental\GRCWA-Compare-Materials\`:

- `figures/CH-RCWA/BG_figures/LER_sources_340pt.pdf`
  ← not script-generated. Found as a static file at `C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Figures\Chapter_4\LER_sources_340pt.pdf` (siblings `LER_sources.pdf` and `LER_sources_280pt.pdf` — earlier size variants — also live there)
- `figures/CH-RCWA/EBL/PSF_Figure_edited.pdf`
  ← not script-generated. Found as a static file at `C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Figures\Chapter_4\PSF_Figure_edited.pdf` (an unedited `PSF_Figure.pdf` also lives there)
- `figures/CH-RCWA/Material_requirements/aspect_ratio.pdf`
  ← not script-generated. Found as a static file at `C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Figures\Chapter_4\aspect_ratio.pdf`
- `figures/CH-RCWA/Unit_Cell_370pt.pdf`
  ← not script-generated. Found as a static file at `C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Figures\Chapter_4\Unit_Cell_370pt.pdf` (several related unit-cell variants — `RCWA_Unit_cell.pdf`, `RCWA_Unit_cell_234pt.pdf`, `RCWA_single_Unit_cell_100pt.pdf`, `RCWA_single_Unit_cell_112pt_20nmHP_H.pdf` — also live there)
- `figures/CH-RCWA/Roughness_Types_256pt.pdf`
  ← not script-generated. Found as a static file at `C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Figures\Chapter_4\Roughness_Types_256pt.pdf` (not to be confused with `src/plot_roughness_figs.py`, whose output filenames are all CSV-stem-derived, not this name)
- `figures/CH-RCWA/EBL/EBL_patterns.jpg`
  ← not script-generated. Found as a static file at `C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Figures\Chapter_4\EBL_patterns.jpg`, alongside its Illustrator source `EBL_patterns.ai` — likely an annotated SEM image
- `figures/CH-RCWA/MCN_mats/MCN_Materials_DE1_aspect1_HPmats.pdf`
  ← `src/plotting.py`, `plot_simulation_result_mat()` — **name mismatch**: the function's `savefig` call is currently hardcoded to write `MCN_Materials_DE1_aspect1_HPtop5mats.pdf` (see `app-rcwa.tex`'s figure of that exact name), not the bare `HPmats.pdf` used here. A `MCN_Materials_DE1_aspect1_HPmats.pdf` file does exist on disk in the project's `figures/` folder, so this is almost certainly an older output of the same function from before its output filename was changed, not reproducible from the script as it stands today
- `figures/CH-RCWA/MCN_mats/MCN_Materials_DE1_Aspect1_HP_mem_50nm_Si3N4.pdf`
  ← `src/plotting.py`, `plot_simulation_result_mem()` (exact filename match)
- `figures/CH-RCWA/MCN_mats/2026-07-01_simulation_results_0.pdf`
  ← `src/plot_roughness_figs.py`, `plot_simulation_results_slice(csv_path, gh)` — output name is derived from the input CSV's stem (`f"{csv_path.stem}.pdf"`), matching `data/2026-07-01_simulation_results_0.csv`
- `figures/CH-RCWA/MCN_mats/MCN_Materials_4-grating-flux.pdf`
  ← `src/4-grating-power.py`, `plot_4g()` (exact filename match)
- `figures/CH-Diamond/Fab_workflow.pdf`

## text/app-rcwa.tex

Graphics:
- `figures/CH-RCWA/MCN_mats/MCN_Materials_DE1_aspect1_HPtop5mats.pdf`
  ← `C:\Users\blair\OneDrive - LA TROBE UNIVERSITY\PhD\Experimental\GRCWA-Compare-Materials\src\plotting.py`, `plot_simulation_result_mat()` (exact filename match); not found under `PhD\Figures`
- `figures/CH-RCWA/constants_Ni.pdf`
  ← **not in `PhD\Figures`**; exists as a static file in the project's own output folder, `GRCWA-Compare-Materials\figures\constants_Ni.pdf`, but is **not currently reproducible from the script**: `GRCWA-Compare-Materials\Archived Scripts\constant-compare.py` has its one `savefig(fname / "constants_Ni.pdf")` call commented out
