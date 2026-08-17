from pathlib import Path
import numpy as np
from xraydb import xray_delta_beta
import ocdb
import matplotlib.pyplot as plt
from data import get_optical_constants  # Uses Henke

from plotting import get_params, colours, names
from thesistools.plotting import add_subfig_label, panel_labeller

wl_range = np.arange(4, 15, 0.5)
e_range = 1240 / wl_range


def delta_beta(compound: str, wavelength: np.ndarray):
    opt_const = []
    for wl in wavelength:
        opt_const.append(1 - get_optical_constants(compound, wl))
    return np.array(opt_const)


# fig, (ax, ax2) = plt.subplots(1, 2)
# ax2 = ax.twinx()
# materials = ["Ni", "W", "SiO2", "Ni3Al"]

# for mat in materials:
# Henke
mat = "Ni"
# delbet = delta_beta(mat, wl_range)
# delta = delbet.real
# beta = np.abs(delbet.imag)
# p = ax.plot(e_range, delta, label=f"Henke: {mat}")
# ax2.plot(
#     e_range, beta, label=f"Henke: {mat}", linestyle="dashed", color=p[0].get_color()
# )

# # Chantler
# p = ax.plot(e_range, xray_delta_beta(mat, 8.907, e_range)[0], label=f"Chantler: {mat}")
# ax2.plot(
#     e_range,
#     xray_delta_beta(mat, 8.907, e_range)[1],
#     label=f"Chantler: {mat}",
#     linestyle="dashed",
#     color=p[0].get_color(),
# )

# # PTB
# [Ni_eV, Ni_n, Ni_n_lb, Ni_n_ub] = ocdb.elements.Ni.n(uncertainties=True, unit="eV")
# [Ni_eV, Ni_k, Ni_k_lb, Ni_k_ub] = ocdb.elements.Ni.k(uncertainties=True, unit="eV")
# p = ax.plot(Ni_eV, 1 - Ni_n, label=f"PTB: {mat}")
# ax2.plot(
#     Ni_eV,
#     Ni_k,
#     label=f"PTB: {mat}",
#     linestyle="dashed",
#     color=p[0].get_color(),
# )

# labeller = panel_labeller()
# for a in [ax, ax2]:
#     # a.set_xscale("log")
#     a.set_xlabel("Energy [eV]")

#     a.legend()
#     add_subfig_label(a, labeller.next())
# ax.set_ylabel(r"$\delta$")
# ax2.set_ylabel(r"$\beta$")
# plt.tight_layout()
# fig_dir = Path(__file__).resolve().parent.parent / "figures"
# fig_dir.mkdir(exist_ok=True)
# fname = fig_dir / "constants_Ni.pdf"
# plt.savefig(fname)
# plt.show()


print(f"Henke: {1 - get_optical_constants('Ni3Al', 13.5)}")
# print(f"Chanktler: {xray_delta_beta('W', 8.907, 91.8)[:2]}")
print(
    f"PTB: {1 - ocdb.materials.Ni3Al.n(13.5)[1][0], np.abs(ocdb.materials.Ni3Al.k(13.5)[1][0])}"
)
