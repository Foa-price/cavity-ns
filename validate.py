"""Validation against Ghia et al. (1982), plus a streamline plot.

    python validate.py                  # Re = 100,  N = 64
    python validate.py --Re 1000 --N 128
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"   # keep SVG text as text (smaller files)
import matplotlib.pyplot as plt

from cavity import solve, centerlines, cell_centre_velocity
import ghia

ap = argparse.ArgumentParser()
ap.add_argument("--Re", type=int, default=100, choices=sorted(ghia.DATA))
ap.add_argument("--N", type=int, default=64)
ap.add_argument("--tol", type=float, default=1e-7)
ap.add_argument("--fmt", default="png", choices=["png", "svg"], help="figure format")
a = ap.parse_args()
N, Re = a.N, a.Re
U_ref, V_ref = ghia.DATA[Re]

u, v, p, info = solve(N, Re, tol=a.tol)
y, u_c, x, v_c = centerlines(u, v)

err_u = np.abs(np.interp(ghia.Y[::-1], y, u_c) - U_ref[::-1]).max()
err_v = np.abs(np.interp(ghia.X[::-1], x, v_c) - V_ref[::-1]).max()
print(f"max deviation from Ghia: u = {err_u:.4f}, v = {err_v:.4f}")

# primary vortex centre: minimum of the stream function psi(x, y) = int_0^y u dy
uc, vc = cell_centre_velocity(u, v)
psi = np.cumsum(uc, axis=1) / N
i, j = np.unravel_index(np.argmin(psi), psi.shape)
print(f"primary vortex centre ~ ({(i + 0.5) / N:.4f}, {(j + 1) / N:.4f})")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax[0].plot(u_c, y, "-", label=f"this solver (N={N})")
ax[0].plot(U_ref, ghia.Y, "o", mfc="none", label="Ghia et al. 1982")
ax[0].set(xlabel="u", ylabel="y", title="u on x = 0.5")
ax[1].plot(x, v_c, "-", label=f"this solver (N={N})")
ax[1].plot(ghia.X, V_ref, "o", mfc="none", label="Ghia et al. 1982")
ax[1].set(xlabel="x", ylabel="v", title="v on y = 0.5")
for a_ in ax:
    a_.grid(alpha=0.3)
    a_.legend()
fig.suptitle(f"Lid-driven cavity, Re = {Re}")
fig.tight_layout()
fig.savefig(f"figures/validation_Re{Re}.{a.fmt}", dpi=150)

g = (np.arange(N) + 0.5) / N
fig, ax = plt.subplots(figsize=(5, 5))
speed = np.hypot(uc, vc).T
ax.streamplot(g, g, uc.T, vc.T, color=speed, cmap="viridis", density=1.6, linewidth=0.8)
ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=f"Streamlines, Re = {Re}")
fig.tight_layout()
fig.savefig(f"figures/streamlines_Re{Re}.{a.fmt}", dpi=150)
