"""Validation against Ghia et al. (1982) at Re = 100, plus a streamline plot."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cavity import solve, centerlines, cell_centre_velocity
import ghia

N, Re = 64, 100
u, v, p, info = solve(N, Re)
y, u_c, x, v_c = centerlines(u, v)

err_u = np.abs(np.interp(ghia.Y[::-1], y, u_c) - ghia.U_RE100[::-1]).max()
err_v = np.abs(np.interp(ghia.X[::-1], x, v_c) - ghia.V_RE100[::-1]).max()
print(f"max deviation from Ghia: u = {err_u:.4f}, v = {err_v:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax[0].plot(u_c, y, "-", label=f"this solver (N={N})")
ax[0].plot(ghia.U_RE100, ghia.Y, "o", mfc="none", label="Ghia et al. 1982")
ax[0].set(xlabel="u", ylabel="y", title="u on x = 0.5")
ax[1].plot(x, v_c, "-", label=f"this solver (N={N})")
ax[1].plot(ghia.X, ghia.V_RE100, "o", mfc="none", label="Ghia et al. 1982")
ax[1].set(xlabel="x", ylabel="v", title="v on y = 0.5")
for a in ax:
    a.grid(alpha=0.3)
    a.legend()
fig.suptitle(f"Lid-driven cavity, Re = {Re}")
fig.tight_layout()
fig.savefig("figures/validation_Re100.png", dpi=150)

uc, vc = cell_centre_velocity(u, v)
g = (np.arange(N) + 0.5) / N
fig, ax = plt.subplots(figsize=(5, 5))
speed = np.hypot(uc, vc).T
ax.streamplot(g, g, uc.T, vc.T, color=speed, cmap="viridis", density=1.6, linewidth=0.8)
ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", title=f"Streamlines, Re = {Re}")
fig.tight_layout()
fig.savefig("figures/streamlines_Re100.png", dpi=150)
