"""
Two-grating EUV interference lithography (EUV-IL) simulation — GRCWA version.

This is a port of the MEEP-based ``euv_grating/two_grating.py`` that swaps the
finite-difference time-domain engine for Rigorous Coupled-Wave Analysis
(``grcwa``).  Two identical transmission gratings are placed side-by-side with a
gap between them.  A single-period RCWA solve supplies the complex diffraction
amplitudes for each order; the Angular Spectrum Method (ASM) then propagates the
combined aperture field to the depth where the +1 order from grating 1 overlaps
the -1 order from grating 2, producing interference fringes with period p/2.

Geometry (z = propagation direction, into the page below the grating):

  Grating 1 (N bars)     gap            Grating 2 (N bars)
  ████████████████   ─────────────────   ████████████████
  │←──── W ────→│   │←──── gap ───→│   │←──── W ────→│

  +1 order ↘                             ↙ -1 order
                  →  overlap zone  ←
                  (fringes, period p/2)

The overlap starts at depth:
    z_start = gap / (2 tan θ₁)    where sin θ₁ = λ / p

Why RCWA gives the same ingredients as the MEEP run:
  * ``diffraction_efficiencies()``  ← ``obj.RT_Solve(byorder=1)``
  * complex amplitudes A_m          ← ``obj.Solve_FieldFourier(last_layer, 0)``
    (the field component along the invariant bar axis, normalised by a vacuum
    reference solve so that A₀ → 1 for an empty cell, exactly as the MEEP code
    uses A_m = T_m / N₀).
"""

from __future__ import annotations

import numpy as np
import grcwa

try:
    from .data import (
        get_optical_constants,
        materials as _MATERIALS,
        densities as _DENSITIES,
    )
except ImportError:  # allow running as a script
    from data import (
        get_optical_constants,
        materials as _MATERIALS,
        densities as _DENSITIES,
    )

# h·c in eV·nm, for wavelength → photon-energy conversion (xraydb works in eV).
_HC_EV_NM = 1239.841984


# ─────────────────────────────────────────────────────────────────────────────
# Optical-constant sources
# ─────────────────────────────────────────────────────────────────────────────
#
# Two sources are available so GRCWA results can be compared against the MEEP
# euv_grating package on equal footing:
#
#   "ocdb" — the measured Optical Constants DataBase (ocdb package), the
#            default.  High-quality PTB/BESSY measurements, but limited to the
#            elements and wavelength ranges actually measured (e.g. Ni: 10–16 nm).
#            Where ocdb has no value (material absent, or wavelength out of the
#            measured range) it falls back automatically to "xraydb".
#   "xraydb" — computed from xraydb's atomic scattering factors (Chantler),
#            n = 1 − δ + iβ, using the curated densities from data.py.
#   "data" — this project's data.get_optical_constants (periodictable / Henke).
#   "meep" — the hand-tabulated (n_real, n_imag) table copied verbatim from
#            MEEP-Claude/euv_grating/materials.py, linearly interpolated in
#            wavelength.  Use this to reproduce the MEEP figures' efficiencies.

# fmt: off
EUV_MATERIALS = {
    'vacuum': { 6.7: (1.0, 0.0),     13.5: (1.0, 0.0),     46.9: (1.0, 0.0)},
    'Si':     { 6.7: (0.99795, 0.000466), 13.5: (0.99872, 0.001736), 46.9: (0.99260, 0.002670)},
    'Si3N4':  { 6.7: (0.99700, 0.000600), 13.5: (0.99740, 0.004100), 46.9: (0.97800, 0.013000)},
    'SiO2':   { 6.7: (0.99720, 0.000550), 13.5: (0.99960, 0.002100), 46.9: (0.98200, 0.011000)},
    'C':      { 6.7: (0.99720, 0.000250), 13.5: (0.99930, 0.000178), 46.9: (0.97700, 0.006000)},
    'B4C':    { 6.7: (0.99710, 0.000280), 13.5: (0.99870, 0.000320), 46.9: (0.98500, 0.004000)},
    'Ni':     { 6.7: (0.97100, 0.005260), 13.5: (0.94940, 0.076100), 46.9: (0.89500, 0.041000)},
    'Cr':     { 6.7: (0.97530, 0.004410), 13.5: (0.94300, 0.057700), 46.9: (0.87600, 0.055000)},
    'Au':     { 6.7: (0.96100, 0.007000), 13.5: (0.94940, 0.059900), 46.9: (0.87300, 0.058000)},
    'Mo':     { 6.7: (0.95200, 0.009800), 13.5: (0.92170, 0.006440), 46.9: (0.93600, 0.018000)},
    'Ru':     { 6.7: (0.95600, 0.008100), 13.5: (0.88870, 0.017270), 46.9: (0.89700, 0.023000)},
    'Zr':     { 6.7: (0.96700, 0.003800), 13.5: (0.96190, 0.005540), 46.9: (0.96400, 0.019000)},
    'Ti':     { 6.7: (0.96100, 0.005300), 13.5: (0.93700, 0.016000), 46.9: (0.92800, 0.007300)},
    'Al':     { 6.7: (0.98900, 0.001300), 13.5: (0.99910, 0.003860), 46.9: (0.97900, 0.013000)},
    'Ta':     { 6.7: (0.95300, 0.012000), 13.5: (0.94200, 0.044000), 46.9: (0.88900, 0.041000)},
    'La':     { 6.7: (0.93500, 0.013000), 13.5: (0.94100, 0.030000), 46.9: (0.91000, 0.036000)},
}
# fmt: on


def meep_optical_constants(material: str, wavelength_nm: float) -> complex:
    """
    Complex refractive index n = n_real + i·n_imag from the MEEP euv_grating
    table, linearly interpolated in wavelength (endpoint-clamped outside the
    tabulated range), matching euv_grating.materials.get_optical_constants.
    """
    if material not in EUV_MATERIALS:
        raise ValueError(
            f"Unknown material '{material}'. "
            f"Available (MEEP table): {sorted(EUV_MATERIALS)}"
        )
    mat = EUV_MATERIALS[material]
    wls = sorted(mat)
    if wavelength_nm in mat:
        nr, ni = mat[wavelength_nm]
    elif wavelength_nm <= wls[0]:
        nr, ni = mat[wls[0]]
    elif wavelength_nm >= wls[-1]:
        nr, ni = mat[wls[-1]]
    else:
        for i in range(len(wls) - 1):
            if wls[i] <= wavelength_nm <= wls[i + 1]:
                t = (wavelength_nm - wls[i]) / (wls[i + 1] - wls[i])
                nr = mat[wls[i]][0] * (1 - t) + mat[wls[i + 1]][0] * t
                ni = mat[wls[i]][1] * (1 - t) + mat[wls[i + 1]][1] * t
                break
    return complex(nr, ni)


def ocdb_optical_constants(material: str, wavelength_nm: float) -> complex:
    """
    Complex refractive index n = n_real + i·k from the ocdb package.

    ocdb returns the index with the n − ik sign convention; we return
    n_real + i·k (positive k) to match grcwa's exp(−iωt) convention and the
    other sources here.

    Raises
    ------
    ValueError if the material is not in ocdb, or the wavelength is outside the
    measured range for that material (ocdb does not extrapolate).
    """
    import ocdb

    mat = None
    for collection in (ocdb.elements, ocdb.compositions, ocdb.materials):
        if hasattr(collection, material):
            mat = getattr(collection, material)
            break
    if mat is None:
        available = [s for s in dir(ocdb.elements) if not s.startswith(("_", "add"))]
        raise ValueError(
            f"'{material}' not found in ocdb. Available elements: {available}"
        )

    # ocdb raises ValueError itself if wavelength is out of the measured range.
    _, n_arr = mat.n(wavelength_nm)
    _, k_arr = mat.k(wavelength_nm)
    return complex(float(np.ravel(n_arr)[0]), float(np.ravel(k_arr)[0]))


def _material_density(material: str) -> float:
    """Mass density [g/cm³] for a material, from data.py's curated values."""
    if material in _DENSITIES:
        return float(_DENSITIES[material])
    obj = _MATERIALS.get(material)
    if obj is not None and getattr(obj, "density", None):
        return float(obj.density)
    from periodictable import formula

    d = formula(material).density
    if not d:
        raise ValueError(
            f"No density available for '{material}'; cannot compute xraydb "
            "optical constants. Add it to data.py's densities table."
        )
    return float(d)


def xraydb_optical_constants(material: str, wavelength_nm: float) -> complex:
    """
    Complex refractive index n = (1 − δ) + i·β computed from xraydb's atomic
    scattering factors, with the photon energy derived from the wavelength and
    the density taken from data.py's curated table.
    """
    import xraydb

    energy_eV = _HC_EV_NM / wavelength_nm
    density = _material_density(material)
    delta, beta, _ = xraydb.xray_delta_beta(material, density, energy_eV)
    return complex(1.0 - delta, beta)


# ─────────────────────────────────────────────────────────────────────────────
# Single-period RCWA engine (replaces the MEEP ``TransmissionGrating``)
# ─────────────────────────────────────────────────────────────────────────────


class GRCWAGrating:
    """
    Single-period 1-D transmission grating solved with GRCWA.

    The structure is periodic in x (the grating-period direction) and invariant
    in y (the bar/long axis).  Light is incident along +z at normal incidence.
    The stack is:  vacuum → grating bars → optional membrane → vacuum.

    Parameters
    ----------
    period_nm : float
        Grating period [nm].
    duty_cycle : float
        Bar width / period (0 < duty_cycle < 1).
    bar_thickness_nm : float
        Bar height [nm].
    bar_material : str
        Absorber material name (resolved via ``data.get_optical_constants``).
    membrane_thickness_nm : float
        Support membrane thickness [nm].  0 = free-standing.
    membrane_material : str
        Membrane material name.
    wavelength_nm : float
        EUV wavelength [nm].
    polarization : str
        'TE' → E along the bars;  'TM' → H along the bars.
    nG : int
        Number of Fourier harmonics (truncation order).
    grid : int
        Real-space grid points per period used to Fourier-transform the
        permittivity profile (in both x and y).
    optical_constants : str
        Source of n,k values: "ocdb" (measured ocdb database, the default,
        falling back to xraydb where ocdb has no value), "xraydb" (computed
        from xraydb scattering factors), "data" (data.get_optical_constants),
        or "meep" (the MEEP euv_grating table, for matching its figures).
    """

    def __init__(
        self,
        period_nm: float = 50.0,
        duty_cycle: float = 0.5,
        bar_thickness_nm: float = 40.0,
        bar_material: str = "Ni",
        membrane_thickness_nm: float = 0.0,
        membrane_material: str = "Si3N4",
        wavelength_nm: float = 13.5,
        polarization: str = "TE",
        nG: int = 101,
        grid: int = 256,
        optical_constants: str = "ocdb",
    ):
        self.period_nm = float(period_nm)
        self.duty_cycle = float(duty_cycle)
        self.bar_thickness_nm = float(bar_thickness_nm)
        self.bar_material = bar_material
        self.membrane_thickness_nm = float(membrane_thickness_nm)
        self.membrane_material = membrane_material
        self.wavelength_nm = float(wavelength_nm)
        self.polarization = polarization.upper()
        self.nG = int(nG)
        self.grid = int(grid)
        self.optical_constants = optical_constants.lower()
        if self.optical_constants not in ("ocdb", "xraydb", "data", "meep"):
            raise ValueError(
                "optical_constants must be 'ocdb', 'xraydb', 'data' or 'meep'"
            )

        # results (populated by run())
        self._amps: dict[int, complex] | None = None
        self._eff: dict[int, float] | None = None
        self._source_used: dict[str, str] = {}  # material → source actually used
        self._ran = False

    # ── geometry helpers ─────────────────────────────────────────────────────

    def _n(self, material: str) -> complex:
        """
        Complex refractive index from the selected optical-constant source.

        The "ocdb" source falls back to "xraydb" whenever ocdb has no value for
        the material at this wavelength (absent material or out-of-range).
        The source actually used is recorded in ``self._source_used``.
        """
        if self.optical_constants == "ocdb":
            try:
                val = ocdb_optical_constants(material, self.wavelength_nm)
                self._source_used[material] = "ocdb"
                return val
            except ValueError:
                val = xraydb_optical_constants(material, self.wavelength_nm)
                self._source_used[material] = "xraydb (ocdb fallback)"
                return val
        if self.optical_constants == "xraydb":
            self._source_used[material] = "xraydb"
            return xraydb_optical_constants(material, self.wavelength_nm)
        if self.optical_constants == "meep":
            self._source_used[material] = "meep"
            return meep_optical_constants(material, self.wavelength_nm)
        self._source_used[material] = "data"
        return get_optical_constants(material, self.wavelength_nm)

    def _eps_grids(self, with_grating: bool) -> list[np.ndarray]:
        """
        Build the flattened permittivity grid(s) for the patterned layers.

        Returns a list with one (Nx*Ny,) array per Add_LayerGrid layer:
        [grating] or [grating, membrane].  When ``with_grating`` is False every
        patterned layer is pure vacuum (the normalisation/reference solve).
        """
        N = self.grid
        eps_vac = 1.0 + 0.0j

        epgrid_g = np.full((N, N), eps_vac, dtype=complex)
        if with_grating:
            n_bar = self._n(self.bar_material)
            start = int(N * (1.0 - self.duty_cycle) / 2.0)
            end = int(N * (1.0 + self.duty_cycle) / 2.0)
            epgrid_g[start:end, :] = n_bar**2

        grids = [epgrid_g.ravel()]

        if self.membrane_thickness_nm > 0:
            epgrid_m = np.full((N, N), eps_vac, dtype=complex)
            if with_grating:
                n_mem = self._n(self.membrane_material)
                epgrid_m[:, :] = n_mem**2
            grids.append(epgrid_m.ravel())

        return grids

    def _build_obj(self, with_grating: bool):
        """Construct, set up, and excite a GRCWA object for one solve."""
        period = self.period_nm
        freq = 1.0 / self.wavelength_nm  # c = 1; length unit = nm

        obj = grcwa.obj(
            self.nG,
            L1=[period, 0.0],
            L2=[0.0, period],
            freq=freq,
            theta=0.0,
            phi=0.0,
            verbose=0,
        )

        # vacuum → grating → (membrane) → vacuum
        obj.Add_LayerUniform(0.0, 1.0)
        obj.Add_LayerGrid(self.bar_thickness_nm, self.grid, self.grid)
        if self.membrane_thickness_nm > 0:
            obj.Add_LayerGrid(self.membrane_thickness_nm, self.grid, self.grid)
        obj.Add_LayerUniform(0.0, 1.0)
        obj.Init_Setup()

        grids = self._eps_grids(with_grating)
        obj.GridLayer_geteps(np.concatenate(grids))

        # TE → s-polarised (E along the invariant y/bar axis)
        # TM → p-polarised (H along the bar axis)
        if self.polarization == "TE":
            obj.MakeExcitationPlanewave(0.0, 0.0, 1.0, 0.0, order=0)
        else:
            obj.MakeExcitationPlanewave(1.0, 0.0, 0.0, 0.0, order=0)

        return obj

    def _order_index(self, obj, m: int) -> int | None:
        """Row in ``obj.G`` for the (m, 0) diffraction order, or None."""
        hit = np.where((obj.G[:, 0] == m) & (obj.G[:, 1] == 0))[0]
        return int(hit[0]) if len(hit) else None

    def _scalar_field(self, obj) -> np.ndarray:
        """Fourier amplitudes of the field component aligned with the bars."""
        fe, fh = obj.Solve_FieldFourier(obj.Layer_N - 1, 0.0)
        # fe = [fex, fey, fez], fh = [fhx, fhy, fhz]; bars run along y.
        return fe[1] if self.polarization == "TE" else fh[1]

    # ── public API ───────────────────────────────────────────────────────────

    def run(self, verbose: bool = True) -> "GRCWAGrating":
        """Solve the grating and the vacuum reference, caching results."""
        grcwa.set_backend("numpy")

        if verbose:
            print(
                f"[GRCWAGrating] solving (λ={self.wavelength_nm} nm, "
                f"p={self.period_nm} nm, bar={self.bar_material} "
                f"{self.bar_thickness_nm:.0f} nm, nG={self.nG}) …"
            )

        # Reference solve (empty cell) → incident amplitude N₀ at order 0.
        obj_vac = self._build_obj(with_grating=False)
        scalar_vac = self._scalar_field(obj_vac)
        i0_vac = self._order_index(obj_vac, 0)
        N0 = complex(scalar_vac[i0_vac])
        if N0 == 0:
            raise RuntimeError("Vacuum reference produced zero incident amplitude.")

        # Grating solve → complex amplitudes A_m = T_m / N₀ and efficiencies.
        obj = self._build_obj(with_grating=True)
        scalar = self._scalar_field(obj)
        _, T_by_order = obj.RT_Solve(byorder=1)

        amps: dict[int, complex] = {}
        eff: dict[int, float] = {}
        max_m = int(np.floor(self.period_nm / self.wavelength_nm))
        for m in range(-max_m, max_m + 1):
            # propagating only:  |m| λ / p < 1
            if abs(m) * self.wavelength_nm / self.period_nm >= 1.0:
                continue
            idx = self._order_index(obj, m)
            if idx is None:
                continue
            amps[m] = complex(scalar[idx]) / N0
            eff[m] = float(np.real(T_by_order[idx]))

        self._amps = amps
        self._eff = eff
        self._ran = True

        if verbose:
            self.print_summary()
        return self

    def complex_amplitudes(self) -> dict[int, complex]:
        """Complex transmitted amplitude A_m per propagating order m."""
        self._check_ran()
        return dict(self._amps)

    def diffraction_efficiencies(self) -> dict[int, float]:
        """Transmission diffraction efficiency η_m per propagating order m."""
        self._check_ran()
        return dict(self._eff)

    def total_transmission(self) -> float:
        """Sum of transmitted power over all propagating orders."""
        self._check_ran()
        return float(sum(self._eff.values()))

    def _check_ran(self) -> None:
        if not self._ran:
            raise RuntimeError("Call .run() before accessing results.")

    def print_summary(self) -> None:
        sep = "=" * 62
        print(f"\n{sep}")
        print("EUV Transmission Grating  –  GRCWA Summary")
        print(sep)
        print(f"  Wavelength    : {self.wavelength_nm} nm")
        print(f"  Period        : {self.period_nm} nm")
        print(f"  Duty cycle    : {self.duty_cycle}")
        print(f"  Bar           : {self.bar_thickness_nm} nm  {self.bar_material}")
        if self.membrane_thickness_nm > 0:
            print(
                f"  Membrane      : {self.membrane_thickness_nm} nm  "
                f"{self.membrane_material}"
            )
        else:
            print("  Membrane      : none (free-standing)")
        print(f"  Polarisation  : {self.polarization}")
        print(f"  Harmonics     : nG = {self.nG}")
        if self._ran:
            eff = self._eff
            print(f"\n  Total transmission : {self.total_transmission():.4f}")
            print(
                f"  First-order eff.   : η₊₁ = {eff.get(1, 0):.4f}, "
                f"η₋₁ = {eff.get(-1, 0):.4f}"
            )
            print(f"  Zeroth-order eff.  : η₀  = {eff.get(0, 0):.4f}")
            print("\n  Propagating orders:")
            for m in sorted(eff):
                bar = "▓" * max(0, int(eff[m] * 40))
                print(f"    m={m:+3d}  η={eff[m]:.4f}  {bar}")
        print(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Two-grating interference (ASM) — same physics as the MEEP version
# ─────────────────────────────────────────────────────────────────────────────


class TwoGratingIL:
    """
    Two-grating EUV-IL simulator using the Angular Spectrum Method, with the
    single-period diffraction amplitudes provided by GRCWA.

    Parameters
    ----------
    n_bars : int
        Number of grating bars per grating (grating width = n_bars * period_nm).
    gap_nm : float
        Edge-to-edge separation between the two gratings [nm].
    period_nm : float
        Grating period [nm].
    duty_cycle : float
        Bar width / period.
    bar_thickness_nm : float
        Bar height [nm].
    bar_material : str
        Absorber material.
    membrane_thickness_nm : float
        Support membrane thickness [nm].  0 = free-standing.
    membrane_material : str
        Membrane material.
    wavelength_nm : float
        EUV wavelength [nm].
    polarization : str
        'TE' or 'TM'.
    nG : int
        Number of Fourier harmonics for the GRCWA solve.
    grid : int
        Real-space grid points per period for the GRCWA permittivity profile.
    n_z : int
        Number of depth samples in the overlap region for the ASM map.
    z_margin : float
        Fractional margin to add on each side of the overlap depth range.
    solid_side_nm : float
        Width of opaque solid mask beyond each grating's outer edge [nm].
        Only affects visualisation; the solid regions are already opaque in
        the ASM.
    """

    def __init__(
        self,
        n_bars: int = 10,
        gap_nm: float = 50_000.0,
        period_nm: float = 50.0,
        duty_cycle: float = 0.5,
        bar_thickness_nm: float = 40.0,
        bar_material: str = "Ni",
        membrane_thickness_nm: float = 0.0,
        membrane_material: str = "Si3N4",
        wavelength_nm: float = 13.5,
        polarization: str = "TE",
        nG: int = 101,
        grid: int = 256,
        n_z: int = 300,
        z_margin: float = 0.15,
        solid_side_nm: float = 10_000.0,
        optical_constants: str = "ocdb",
    ):
        self.n_bars = int(n_bars)
        self.gap_nm = float(gap_nm)
        self.period_nm = float(period_nm)
        self.duty_cycle = float(duty_cycle)
        self.bar_thickness_nm = float(bar_thickness_nm)
        self.bar_material = bar_material
        self.membrane_thickness_nm = float(membrane_thickness_nm)
        self.membrane_material = membrane_material
        self.wavelength_nm = float(wavelength_nm)
        self.polarization = polarization.upper()
        self.nG = int(nG)
        self.grid = int(grid)
        self.n_z = int(n_z)
        self.z_margin = float(z_margin)
        self.solid_side_nm = float(solid_side_nm)
        self.optical_constants = optical_constants.lower()

        # Derived geometry
        self.grating_width_nm = self.n_bars * self.period_nm
        W = self.grating_width_nm
        g = self.gap_nm

        # Grating centres (grating 1 on the left, grating 2 on the right)
        self.g1_center_nm = -(W / 2.0 + g / 2.0)
        self.g2_center_nm = +(W / 2.0 + g / 2.0)

        # First-order diffraction geometry
        sin_t1 = wavelength_nm / period_nm
        if sin_t1 >= 1.0:
            raise ValueError(
                f"First order is evanescent: λ/p = {sin_t1:.3f} ≥ 1. "
                "Choose a smaller wavelength or larger period."
            )
        self.sin_theta1 = sin_t1
        self.cos_theta1 = float(np.sqrt(1.0 - sin_t1**2))
        self.tan_theta1 = sin_t1 / self.cos_theta1
        self.theta1_deg = float(np.degrees(np.arcsin(sin_t1)))

        # Depth landmarks for the overlap zone
        self.z_overlap_start_nm = g / (2.0 * self.tan_theta1)
        self.z_overlap_full_nm = (g + W) / (2.0 * self.tan_theta1)
        self.z_overlap_end_nm = (g + 2.0 * W) / (2.0 * self.tan_theta1)

        # Fringe period in interference region
        self.fringe_period_nm = period_nm / 2.0

        # Single-period GRCWA simulation
        self._single = GRCWAGrating(
            period_nm=period_nm,
            duty_cycle=duty_cycle,
            bar_thickness_nm=bar_thickness_nm,
            bar_material=bar_material,
            membrane_thickness_nm=membrane_thickness_nm,
            membrane_material=membrane_material,
            wavelength_nm=wavelength_nm,
            polarization=polarization,
            nG=nG,
            grid=grid,
            optical_constants=optical_constants,
        )

        # Results (populated by run())
        self._amps: dict[int, complex] | None = None
        self._x_nm: np.ndarray | None = None
        self._z_nm: np.ndarray | None = None
        self._intensity: np.ndarray | None = None
        self._norm: float = 1.0  # incident-power normalisation of self._intensity
        self._z_image: float | None = None  # located aerial-image plane [nm]
        self._ran = False

    # ── public interface ─────────────────────────────────────────────────────

    def run(self, verbose: bool = True) -> None:
        """
        1. Run single-period GRCWA to get complex diffraction amplitudes.
        2. Build the two-grating aperture field.
        3. Propagate with ASM to the interference (overlap) region.
        """
        if verbose:
            print("[TwoGratingIL] Running single-period GRCWA simulation …")
        self._single.run(verbose=verbose)

        self._amps = self._single.complex_amplitudes()

        eff = self._single.diffraction_efficiencies()
        eta1 = (eff.get(1, 0.0) + eff.get(-1, 0.0)) / 2.0
        if verbose:
            print(
                f"[TwoGratingIL] η±1 = {eta1:.5f}  (single grating, symmetric average)"
            )
            print(
                f"[TwoGratingIL] θ₁ = {self.theta1_deg:.2f}°, "
                f"z_overlap_start = {self.z_overlap_start_nm / 1e3:.2f} µm, "
                f"fringe period = {self.fringe_period_nm:.1f} nm"
            )
            print("[TwoGratingIL] Running ASM propagation …")

        self._asm_propagate()
        self._ran = True

        if verbose:
            print("[TwoGratingIL] Done.")

    def diffraction_efficiencies(self) -> dict[int, float]:
        """Single-grating diffraction efficiencies from GRCWA."""
        self._check_ran()
        return self._single.diffraction_efficiencies()

    def interference_map(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (x_nm, z_nm, intensity_2d) for the overlap region.

        intensity_2d has shape (len(x_nm), len(z_nm)).
        x = 0 is the midpoint between the two gratings.
        z = 0 is the grating exit plane; z increases with depth.
        """
        self._check_ran()
        return self._x_nm.copy(), self._z_nm.copy(), self._intensity.copy()

    def overlap_plane_nm(self) -> float:
        """
        Depth of the aerial-image plane [nm], located from the field for the
        current parameters (the brightest ±1 overlap within [z_start, z_end]).
        This is the default plane used by ``aerial_image``, ``image_nils`` and
        the overlap-intensity methods.
        """
        self._check_ran()
        return self._z_image

    def aerial_image(self, z_nm: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        1-D intensity linecut at a given depth.

        Parameters
        ----------
        z_nm : depth below grating exit [nm].  Default = the located aerial-image
               plane (``overlap_plane_nm()``), i.e. the brightest overlap depth
               for the current parameters — not the geometric max-width plane.

        Returns
        -------
        (x_nm, intensity)
        """
        self._check_ran()
        if z_nm is None:
            z_nm = self._z_image
        iz = int(np.argmin(np.abs(self._z_nm - z_nm)))
        return self._x_nm.copy(), self._intensity[:, iz].copy()

    def image_nils(self, z_nm: float | None = None) -> float:
        """
        Normalised Image Log-Slope (NILS) of the interference fringes in the
        overlap region at depth ``z_nm`` (default: the located image plane).

            NILS = w · |d ln I / dx|  evaluated at the fringe edges,

        with ``w`` the nominal half-pitch of the aerial image (the fringe
        period is p/2 for two-grating IL, so equal line/space gives
        w = fringe_period / 2).  NILS is the standard lithographic printability
        metric: it is independent of the intensity normalisation (the log
        derivative cancels any constant scaling) and larger values mean sharper,
        more printable fringes (NILS ≳ 2 is a common rule of thumb).

        Returns 0.0 if no fringe edges are found (e.g. no overlap).
        """
        x_nm, I = self.aerial_image(z_nm)

        # Focus on the central, fully-overlapped fringes (a few periods each side).
        window = 2.0 * self.fringe_period_nm
        mask = np.abs(x_nm) <= window
        if np.count_nonzero(mask) < 5:
            mask = np.ones_like(x_nm, dtype=bool)
        x = x_nm[mask]
        Iw = I[mask]
        if Iw.max() <= 0:
            return 0.0

        # d(ln I)/dx; floor the intensity so log() is finite at the fringe minima.
        floor = Iw.max() * 1e-6
        dln_I = np.gradient(np.log(np.clip(Iw, floor, None)), x)

        # Evaluate the log-slope at the fringe edges = mid-intensity crossings.
        threshold = 0.5 * (Iw.max() + Iw.min())
        crossings = np.where(np.diff(np.sign(Iw - threshold)) != 0)[0]
        ils = (
            float(np.mean(np.abs(dln_I[crossings])))
            if len(crossings)
            else float(np.max(np.abs(dln_I)))
        )

        w = self.fringe_period_nm / 2.0
        return float(w * ils)

    def image_contrast(self, z_nm: float | None = None) -> float:
        """
        Normalised-image-log-slope contrast:  NILS / π.

        An ideal sinusoidal (unit-modulation) aerial image has NILS = π, so this
        ratio is 1.0 for a perfect fringe and scales with fringe sharpness —
        a printability-weighted contrast in [0, ~1].
        """
        return self.image_nils(z_nm) / np.pi

    def overlap_peak_intensity(self, z_nm: float | None = None) -> float:
        """
        Peak aerial-image intensity of the two overlapping ±1 beams at the gap
        centre, at depth ``z_nm`` (default: the located image plane).

        The search is restricted to the central overlap region so the result is
        the ±1 interference peak, not the bright zero-order beams that sit at the
        grating positions (±(W+gap)/2, well outside the overlap).
        """
        x_nm, I = self.aerial_image(z_nm)
        window = min(self.grating_width_nm / 2.0, 10.0 * self.fringe_period_nm)
        window = max(window, self.fringe_period_nm)
        mask = np.abs(x_nm) <= window
        return float(I[mask].max()) if np.any(mask) else float(I.max())

    def overlap_peak_vs_incident(self, z_nm: float | None = None) -> float:
        """
        Peak overlap intensity relative to the incident beam intensity (= 1
        before the grating) — the true intensity enhancement, including the
        grating's absorption/transmission loss.

        The stored aerial image is normalised to incident *power* (divided by
        Σ|A_m|², i.e. as if the grating were lossless); multiplying the peak
        back by that same normalisation factor restores incident-intensity
        units.  For two coherent ±1 beams this is ≈ 4·|A₁|² ≈ 4·η±1/cosθ₁,
        raised somewhat by the higher diffraction orders and reduced by
        absorption.
        """
        self._check_ran()
        return self.overlap_peak_intensity(z_nm) * self._norm

    def overlap_geometry(self) -> dict:
        """
        Return a dict summarising the overlap-region geometry.

        Keys
        ----
        z_start_nm, z_full_nm, z_end_nm : depth landmarks [nm]
        overlap_width_at_full_nm        : x-width of the fully-overlapped region
        fringe_period_nm                : expected p/2 fringe period
        theta1_deg                      : ±1 diffraction half-angle [degrees]
        """
        geo = dict(
            z_start_nm=self.z_overlap_start_nm,
            z_full_nm=self.z_overlap_full_nm,
            z_end_nm=self.z_overlap_end_nm,
            overlap_width_at_full_nm=self.grating_width_nm,
            fringe_period_nm=self.fringe_period_nm,
            theta1_deg=self.theta1_deg,
        )
        if self._ran:
            # Field-located aerial-image plane (brightest overlap).
            geo["z_image_nm"] = self._z_image
        return geo

    # ── private helpers ──────────────────────────────────────────────────────

    def _check_ran(self) -> None:
        if not self._ran:
            raise RuntimeError("Call .run() before accessing results.")

    def interference_map_orders(
        self,
        max_order: int | None = None,
        orders: "list[int] | None" = None,
        x_half_nm: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interference map reconstructed from a subset of diffraction orders.

        Parameters
        ----------
        max_order : keep only orders with |m| ≤ max_order.  None = all orders.
        orders : explicit list of orders to keep (overrides ``max_order``),
                 e.g. ``[-1, 1]`` for an isolated first-order pair.
        x_half_nm : crop the map to x ∈ [−x_half_nm, +x_half_nm].  None uses the
                 default crop centred on the gap (good for fringes, but hides the
                 straight-through zero order which travels at the grating x).

        Returns
        -------
        (x_nm, z_nm, intensity_2d) — same layout as ``interference_map``.
        """
        self._check_ran()
        if orders is not None:
            keep = set(orders)
            amps = {m: a for m, a in self._amps.items() if m in keep}
        elif max_order is None:
            amps = self._amps
        else:
            amps = {m: a for m, a in self._amps.items() if abs(m) <= max_order}
        x_nm, z_nm, intensity, _ = self._propagate(amps, x_half_nm=x_half_nm)
        return x_nm, z_nm, intensity

    def _asm_propagate(self) -> None:
        """Propagate with all orders and cache the result on the instance."""
        self._x_nm, self._z_nm, self._intensity, self._norm = self._propagate(
            self._amps
        )
        self._z_image = self._locate_overlap_plane()

    def _locate_overlap_plane(self) -> float:
        """
        Locate the aerial-image plane for the current parameters: the depth,
        within the geometric overlap zone [z_start, z_end], where the central
        (±1) interference is brightest.

        The geometric z_overlap_full is the plane of maximum overlap *width*, but
        the finite-beam / Talbot structure of the field puts the maximum overlap
        *intensity* at a somewhat different depth, so we find it from the field
        rather than assume z_overlap_full.
        """
        x, z, I = self._x_nm, self._z_nm, self._intensity
        window = min(self.grating_width_nm / 2.0, 10.0 * self.fringe_period_nm)
        window = max(window, self.fringe_period_nm)
        cmask = np.abs(x) <= window
        if not np.any(cmask):
            cmask = np.ones_like(x, dtype=bool)
        inzone = (z >= self.z_overlap_start_nm) & (z <= self.z_overlap_end_nm)
        if not np.any(inzone):
            inzone = np.ones_like(z, dtype=bool)
        # Mean central-window intensity vs depth (robust to fringe phase).
        mean_I = I[cmask][:, inzone].mean(axis=0)
        z_zone = z[inzone]
        return float(z_zone[int(np.argmax(mean_I))])

    def _propagate(
        self, amps: dict[int, complex], x_half_nm: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build the two-grating aperture field from ``amps`` and propagate it
        to the overlap region with the Angular Spectrum Method.

        Returns (x_nm, z_nm, intensity) with intensity shaped (nx, nz).
        """
        p = self.period_nm
        W = self.grating_width_nm
        wl = self.wavelength_nm
        gap = self.gap_nm

        # ── Spatial sampling ──────────────────────────────────────────────
        # Nyquist: Δx ≤ p/2.  Use p/8 for 4× oversampling of the fringes.
        dx = p / 8.0

        # The ±1 orders shift laterally by z_max × tan(θ₁) at the deepest
        # propagation depth.  The FFT domain must be wide enough that they
        # do not wrap around and appear as ghost beams in the gap region.
        z_max_prop = self.z_overlap_end_nm * (1.0 + self.z_margin)
        pad = z_max_prop * self.tan_theta1 + W

        x_min = self.g1_center_nm - W / 2.0 - pad
        x_max = self.g2_center_nm + W / 2.0 + pad
        n_x = int(np.ceil((x_max - x_min) / dx))
        if n_x % 2:
            n_x += 1
        x_arr = x_min + np.arange(n_x) * dx  # [nm]

        # ── Build aperture field E(x, 0) ─────────────────────────────────
        # Each grating contributes:  Σ_m A_m exp(i k_xm (x - x_center))
        # multiplied by the grating's rectangular window.
        E_ap = np.zeros(n_x, dtype=complex)

        g1_mask = (x_arr >= self.g1_center_nm - W / 2) & (
            x_arr < self.g1_center_nm + W / 2
        )
        g2_mask = (x_arr >= self.g2_center_nm - W / 2) & (
            x_arr < self.g2_center_nm + W / 2
        )

        for m, A_m in amps.items():
            kxm_nm = 2.0 * np.pi * m / p  # k_x in rad/nm
            E_ap[g1_mask] += A_m * np.exp(
                1j * kxm_nm * (x_arr[g1_mask] - self.g1_center_nm)
            )
            E_ap[g2_mask] += A_m * np.exp(
                1j * kxm_nm * (x_arr[g2_mask] - self.g2_center_nm)
            )

        # ── Angular spectrum ──────────────────────────────────────────────
        E_spec = np.fft.fft(E_ap)
        kx_arr = 2.0 * np.pi * np.fft.fftfreq(n_x, d=dx)  # rad/nm

        k_tot = 2.0 * np.pi / wl  # rad/nm
        kz_arr = np.zeros(n_x, dtype=complex)
        prop = kx_arr**2 < k_tot**2
        kz_arr[prop] = np.sqrt(k_tot**2 - kx_arr[prop] ** 2)
        # evanescent waves (kz_arr == 0) contribute zero propagation

        # ── Depth range: the overlap zone ─────────────────────────────────
        z_start = self.z_overlap_start_nm * (1.0 - self.z_margin)
        z_end = self.z_overlap_end_nm * (1.0 + self.z_margin)
        z_arr = np.linspace(z_start, z_end, self.n_z)

        # ── Propagate ─────────────────────────────────────────────────────
        intensity = np.zeros((n_x, self.n_z))
        for iz, z in enumerate(z_arr):
            E_z = np.fft.ifft(E_spec * np.exp(1j * kz_arr * z))
            intensity[:, iz] = np.abs(E_z) ** 2

        # ── Normalise so that incident intensity = 1 per unit area ────────
        total_aperture_power = np.sum(np.abs(E_ap) ** 2) * dx
        incident_power = 2.0 * W  # unit amplitude over 2×W aperture
        norm = (
            total_aperture_power / incident_power if total_aperture_power > 0 else 1.0
        )
        intensity /= norm

        # ── Crop (regime-aware, centred on the gap) ───────────────────────
        if x_half_nm is None:
            # The overlap zone is a triangle in (x, z): it touches x=0 at
            # z_overlap_start, widens to ±W/2 at z_overlap_full, and closes at
            # z_overlap_end — so it never exceeds ±W/2.  The ±1 beams enter from
            # the grating centres at ±(W+gap)/2.  Framing to (W+gap)/2 (plus the
            # depth margin) shows the whole overlap and the converging beams in
            # both W≪gap and W≫gap regimes; the old max(2W, …) heuristic blew
            # the view up to ±2W (mostly empty single-beam space) when W≫gap,
            # leaving the centre overlap a tiny, washed-out sliver.
            x_half_nm = 0.5 * (self.grating_width_nm + gap) * (1.0 + self.z_margin)

        crop_mask = (x_arr >= -x_half_nm) & (x_arr <= x_half_nm)

        return x_arr[crop_mask], z_arr, intensity[crop_mask, :], float(norm)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────


def plot_grating_schematic(tg: "TwoGratingIL", ax=None):
    """
    Cross-section schematic of the two-grating mask and the ±1 beam paths.

    Shows  solid | grating 1 | solid gap | grating 2 | solid  along x, with the
    ±1 order inner edges converging into the shaded interference zone.  Depth
    increases downward (incident EUV enters from the top).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ax = ax or plt.gca()

    W_um = tg.grating_width_nm / 1e3
    gap_um = tg.gap_nm / 1e3
    sol_um = tg.solid_side_nm / 1e3
    g1c_um = tg.g1_center_nm / 1e3
    g2c_um = tg.g2_center_nm / 1e3
    t = tg.tan_theta1
    z_end_um = tg.z_overlap_end_nm * (1.0 + tg.z_margin) / 1e3

    mask_h = max(1.5, z_end_um * 0.03)
    solid_kw = dict(color="#555555", alpha=0.90)
    grat_kw = dict(color="#5B7DB1", alpha=0.90)

    # Mask cross-section (just above z = 0)
    x_l = g1c_um - W_um / 2 - sol_um
    ax.add_patch(
        Rectangle((x_l, -mask_h), sol_um, mask_h, label="Solid mask", **solid_kw)
    )
    ax.add_patch(
        Rectangle(
            (g1c_um - W_um / 2, -mask_h),
            W_um,
            mask_h,
            label=f"Grating ({tg.n_bars}×{tg.period_nm:.0f} nm)",
            **grat_kw,
        )
    )
    ax.text(
        g1c_um,
        -mask_h / 2,
        "G1",
        ha="center",
        va="center",
        fontsize=7,
        color="white",
        fontweight="bold",
    )
    ax.add_patch(Rectangle((g1c_um + W_um / 2, -mask_h), gap_um, mask_h, **solid_kw))
    ax.text(
        0,
        -mask_h / 2,
        f"gap = {gap_um:.0f} µm",
        ha="center",
        va="center",
        fontsize=6,
        color="white",
    )
    ax.add_patch(Rectangle((g2c_um - W_um / 2, -mask_h), W_um, mask_h, **grat_kw))
    ax.text(
        g2c_um,
        -mask_h / 2,
        "G2",
        ha="center",
        va="center",
        fontsize=7,
        color="white",
        fontweight="bold",
    )
    x_r = g2c_um + W_um / 2
    ax.add_patch(Rectangle((x_r, -mask_h), sol_um, mask_h, **solid_kw))
    ax.axhline(0, color="#AAAAAA", lw=0.7, ls="-", alpha=0.5)

    # Zero-order (undiffracted) beams: travel straight down from each grating.
    ax.plot(
        [g1c_um, g1c_um],
        [0.0, z_end_um],
        color="#BBBBBB",
        lw=1.3,
        ls=":",
        label="0 order (undiffracted)",
    )
    ax.plot([g2c_um, g2c_um], [0.0, z_end_um], color="#BBBBBB", lw=1.3, ls=":")

    # ±1 order inner-edge rays that cross in the overlap zone
    z_ray = np.linspace(0.0, z_end_um, 300)
    ax.plot(
        -gap_um / 2 + z_ray * t,
        z_ray,
        color="#E05C5C",
        lw=1.4,
        ls="--",
        label="+1 order (G1)",
    )
    ax.plot(
        +gap_um / 2 - z_ray * t,
        z_ray,
        color="#06B6D4",
        lw=1.4,
        ls="--",
        label="−1 order (G2)",
    )

    # Interference (overlap) diamond
    z_ov = np.linspace(tg.z_overlap_start_nm, tg.z_overlap_end_nm, 100) / 1e3
    x_ov_r = np.minimum(-gap_um / 2 + z_ov * t, gap_um / 2 + W_um - z_ov * t)
    x_ov_l = np.maximum(gap_um / 2 - z_ov * t, -gap_um / 2 - W_um + z_ov * t)
    valid = x_ov_r >= x_ov_l
    ax.fill_betweenx(
        z_ov[valid],
        x_ov_l[valid],
        x_ov_r[valid],
        color="#F59E0B",
        alpha=0.35,
        label="Interference zone",
    )

    ax.set_xlim(x_l - sol_um * 0.05, x_r + sol_um * 1.05)
    ax.set_ylim(z_end_um, -mask_h * 1.5)
    ax.invert_yaxis()
    ax.set_xlabel("x  [µm]")
    ax.set_ylabel("Depth  [µm]")
    ax.set_title(
        f"Two-grating EUV-IL schematic\n"
        f"θ₁ = {tg.theta1_deg:.1f}°  |  z_overlap start = "
        f"{tg.z_overlap_start_nm / 1e3:.1f} µm"
    )
    ax.legend(fontsize=7, loc="lower right")
    return ax


def plot_interference_map(
    tg: "TwoGratingIL",
    x_nm,
    z_nm,
    intensity,
    ax=None,
    vmax=None,
    vmin=None,
    title=None,
    cmap="inferno",
    x_um=False,
    log=False,
    log_decades=4.0,
):
    """
    Draw one interference intensity map (x vertical, depth horizontal).

    log : use a logarithmic colour scale spanning ``log_decades`` below vmax.
          Appropriate when several diffraction orders of very different strength
          share one figure; zeros render as the colormap's lowest colour.
    """
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from matplotlib.colors import LogNorm

    ax = ax or plt.gca()
    x = x_nm / 1e3 if x_um else x_nm

    if log:
        vmax = vmax if vmax else float(intensity.max())
        vmin = vmin if vmin else vmax / 10.0**log_decades
        cmap_obj = mpl.colormaps[cmap].copy()
        floor = cmap_obj(0.0)
        cmap_obj.set_bad(floor)  # masked (≤0) values
        cmap_obj.set_under(floor)  # below vmin
        im = ax.pcolormesh(
            z_nm / 1e3,
            x,
            intensity,
            shading="auto",
            cmap=cmap_obj,
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
        ax.set_facecolor(floor)
    else:
        im = ax.pcolormesh(
            z_nm / 1e3, x, intensity, shading="auto", cmap=cmap, vmin=0, vmax=vmax
        )

    ax.set_xlabel("Depth z  [µm]")
    ax.set_ylabel("x  [µm]" if x_um else "x  [nm]  (gap centre = 0)")
    ax.set_title(title or "EUV-IL interference (GRCWA + ASM)")
    return im


def make_main_figure(tg: "TwoGratingIL", save_path: str | None = None):
    """
    Three-panel summary recreating the MEEP ``plot_two_grating_summary`` layout:
      top-left  : beam-path schematic
      top-right : 2-D interference map (overlap region, linear, x horizontal,
                  depth vertical, with overlap-zone markers)
      bottom    : 1-D aerial-image linecut at z_overlap_full
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = gridspec.GridSpec(2, 2, figure=fig)

    plot_grating_schematic(tg, ax=fig.add_subplot(gs[0, 0]))

    # ── Interference map: x horizontal, depth vertical (inverted), linear ──
    ax_map = fig.add_subplot(gs[0, 1])
    x_nm, z_nm, I = tg.interference_map()
    im = ax_map.pcolormesh(
        x_nm, z_nm / 1e3, I.T, cmap="inferno", shading="auto", vmin=0
    )
    fig.colorbar(im, ax=ax_map, label="Normalised intensity")
    for z_val, lbl in (
        (tg.z_overlap_start_nm, "overlap start"),
        (tg.z_overlap_full_nm, "full overlap"),
        (tg.z_overlap_end_nm, "overlap end"),
    ):
        ax_map.axhline(z_val / 1e3, color="cyan", lw=0.8, ls="--", alpha=0.7)
        ax_map.text(
            x_nm[-1] * 0.97,
            z_val / 1e3,
            lbl,
            color="cyan",
            fontsize=6,
            ha="right",
            va="bottom",
        )
    # Field-located aerial-image plane (where measurements are actually taken).
    ax_map.axhline(tg.overlap_plane_nm() / 1e3, color="lime", lw=1.1, ls="-",
                   alpha=0.9)
    ax_map.text(x_nm[0] * 0.97, tg.overlap_plane_nm() / 1e3, "image plane",
                color="lime", fontsize=6, ha="left", va="bottom")
    ax_map.invert_yaxis()
    ax_map.set_xlabel("x  [nm]  (gap centre = 0)")
    ax_map.set_ylabel("Depth below grating  [µm]")
    ax_map.set_title(
        f"EUV-IL interference map\n"
        f"N = {tg.n_bars} bars, gap = {tg.gap_nm / 1e3:.0f} µm, "
        f"p = {tg.period_nm:.0f} nm, λ = {tg.wavelength_nm} nm"
    )

    # ── Linecut at full overlap ──
    ax_cut = fig.add_subplot(gs[1, 0])
    z_cut = tg.overlap_plane_nm()
    xc, Ic = tg.aerial_image(z_cut)
    nils = tg.image_nils(z_cut)
    contrast = tg.image_contrast(z_cut)  # NILS / π
    ax_cut.plot(xc, Ic, color="#5B7DB1", lw=1.5)
    ax_cut.fill_between(xc, 0, Ic, alpha=0.2, color="#5B7DB1")
    ax_cut.axhline(Ic.max(), color="gray", lw=0.7, ls=":", alpha=0.6)
    ax_cut.axhline(Ic.min(), color="gray", lw=0.7, ls=":", alpha=0.6)
    ax_cut.set_xlabel("x  [nm]  (gap centre = 0)")
    ax_cut.set_ylabel("Normalised intensity")
    ax_cut.set_ylim(0, None)
    ax_cut.set_title(
        f"Aerial image at z = {z_cut / 1e3:.2f} µm  —  "
        f"contrast = NILS/π = {contrast:.3f}  —  "
        f"fringe period = {tg.fringe_period_nm:.0f} nm"
    )

    # ── Linecut at centre overlap ──
    ax_cut2 = fig.add_subplot(gs[1, 1])
    z_cut = tg.overlap_plane_nm()
    xc, Ic = tg.aerial_image(z_cut)
    ax_cut2.plot(xc, Ic, color="#5B7DB1", lw=1.5)
    ax_cut2.fill_between(xc, 0, Ic, alpha=0.2, color="#5B7DB1")
    ax_cut2.axhline(Ic.max(), color="gray", lw=0.7, ls=":", alpha=0.6)
    ax_cut2.axhline(Ic.min(), color="gray", lw=0.7, ls=":", alpha=0.6)
    ax_cut2.set_xlabel("x  [nm]  (gap centre = 0)")
    ax_cut2.set_ylabel("Normalised intensity")
    ax_cut2.set_ylim(0, None)
    ax_cut2.set_title(
        f"Aerial image at z = {z_cut / 1e3:.2f} µm  —  "
        f"fringe period = {tg.fringe_period_nm:.0f} nm"
        f"Spanning {tg.gap_nm * 1e3} um only"
    )
    ax_cut2.set_xlim(-tg.gap_nm / 2, tg.gap_nm / 2)

    eff = tg.diffraction_efficiencies()
    eta1 = (eff.get(1, 0.0) + eff.get(-1, 0.0)) / 2.0
    fig.suptitle(
        f"EUV-IL Two-Grating Interference (GRCWA)  |  λ = {tg.wavelength_nm} nm  "
        f"P = {tg.period_nm:.0f} nm  N = {tg.n_bars} bars  "
        f"gap = {tg.gap_nm / 1e3:.0f} µm\n"
        f"η±1 = {eta1:.4f}  |  fringe period = {tg.fringe_period_nm:.0f} nm  |  "
        f"contrast = NILS/π = {contrast:.3f}",
        fontsize=11,
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
    return fig


def make_order_buildup_figure(tg: "TwoGratingIL", save_path: str | None = None):
    """
    Per-order panels showing the field carried by each isolated diffraction
    order: m = 0 (undiffracted, straight through at the grating positions),
    m = ±1, ±2, ±3 (the diffracted beams that converge and interfere), and a
    final panel with all orders combined.

    A wide field of view is used so the straight-through zero order — which
    travels at the grating x-positions, far from the gap centre — is visible
    alongside the diverging higher orders.
    """
    import matplotlib.pyplot as plt

    avail = set(tg._amps.keys())

    # Wide enough to span both gratings and their beam fans.
    x_half = tg.gap_nm / 2.0 + 2.0 * tg.grating_width_nm

    # Build the panel list: isolated order pairs that actually propagate.
    panels: list[tuple[list[int] | None, str]] = []
    for k in (0, 1, 2, 3):
        if k == 0:
            sel = [0]
            label = "Order m = 0  (undiffracted)"
        else:
            sel = [m for m in (-k, k) if m in avail]
            label = f"Order m = ±{k}"
        if sel:
            panels.append((sel, label))
    panels.append((None, "All orders"))

    # Precompute every map so the panels share one colour scale.
    maps = []
    for sel, label in panels:
        if sel is None:
            x_nm, z_nm, I = tg.interference_map_orders(x_half_nm=x_half)
        else:
            x_nm, z_nm, I = tg.interference_map_orders(orders=sel, x_half_nm=x_half)
        maps.append((label, x_nm, z_nm, I))
    # Shared log colour scale so the weak high orders (η₃ ≪ η₀) stay visible.
    vmax = max(float(I.max()) for _, _, _, I in maps)
    vmin = vmax / 1e4

    ncols = 3
    nrows = (len(maps) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), constrained_layout=True
    )
    axes = np.atleast_1d(axes).ravel()

    im = None
    for ax, (label, x_nm, z_nm, I) in zip(axes, maps):
        im = plot_interference_map(
            tg,
            x_nm,
            z_nm,
            I,
            ax=ax,
            vmax=vmax,
            vmin=vmin,
            title=label,
            x_um=True,
            log=True,
        )
    for ax in axes[len(maps) :]:
        ax.axis("off")

    fig.colorbar(im, ax=axes.tolist(), label="Intensity (norm., log)", shrink=0.7)

    fig.suptitle(
        f"Per-order build-up of the EUV-IL image (GRCWA)  |  "
        f"λ = {tg.wavelength_nm} nm  P = {tg.period_nm:.0f} nm  "
        f"N = {tg.n_bars} bars  gap = {tg.gap_nm / 1e3:.0f} µm",
        fontsize=12,
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Windows consoles default to cp1252; the summaries use Greek/box glyphs.
    import sys

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # ── Optical-constant source comparison (single grating) ──
    # ocdb is the default source; its Ni data covers 10–16 nm.  At 13.5 nm all
    # four sources are available; at 6.7 nm ocdb is out of range for Ni and
    # transparently falls back to xraydb.
    print("\n--- n,k source comparison: Ni, 50 nm bar, p=50 nm, TE ---")
    # header = f"  {'src':6s} {'λ(nm)':>6s} {'n (Ni)':>22s} {'used':>22s} {'η±1':>8s}"
    # for wl in (4.23, 6.7):
    #     print(header if wl == 13.5 else "")
    #     for src in ("ocdb", "xraydb", "data", "meep"):
    #         g = GRCWAGrating(
    #             period_nm=50.0,
    #             duty_cycle=0.5,
    #             bar_thickness_nm=50.0,
    #             bar_material="Ni",
    #             wavelength_nm=wl,
    #             polarization="TE",
    #             optical_constants=src,
    #         )
    #         g.run(verbose=False)
    #         eff = g.diffraction_efficiencies()
    #         n = g._n("Ni")
    #         eta1 = (eff.get(1, 0.0) + eff.get(-1, 0.0)) / 2.0
    #         print(
    #             f"  {src:6s} {wl:6.1f} {n.real:8.5f}+{n.imag:.5f}i "
    #             f"{g._source_used['Ni']:>22s} {eta1:8.5f}"
    #         )
    wl = 4.23
    # Two-grating EUV-IL using the default ocdb optical constants at 13.5 nm.
    il = TwoGratingIL(
        n_bars=500,
        gap_nm=50_000.0,
        period_nm=100.0,
        duty_cycle=0.5,
        bar_thickness_nm=40.0,
        bar_material="Ni",
        wavelength_nm=wl,
        polarization="TE",
        n_z=1_000,
        solid_side_nm=10_000.0,
        optical_constants="xraydb",
    )
    il.run(verbose=True)

    geo = il.overlap_geometry()
    print("\nOverlap geometry:")
    for k, v in geo.items():
        print(f"  {k:28s}: {v:.3f}")

    print(
        f"\nOverlap NILS = {il.image_nils():.3f}  |  "
        f"contrast = NILS/π = {il.image_contrast():.3f}"
    )

    try:
        import matplotlib.pyplot as plt

        make_main_figure(il, save_path="two_grating_grcwa.png")
        # make_order_buildup_figure(il, save_path="two_grating_grcwa_orders.png")
        plt.show()
    except ImportError:
        print("matplotlib not available — skipping plots.")
