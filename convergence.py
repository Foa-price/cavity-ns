"""
Grid convergence study at Re = 100.
No analytic solution exists, so each grid is compared with a fine reference grid
(N = 128) along the centreline x = 0.5. Expected slope: about 2 (second-order scheme).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cavity import solve, centerlines

Re, N_ref = 100, 128
grids = [16, 32, 64]

u, v, _, _ = solve(N_ref, Re, verbose=False)
y_ref, u_ref, _, _ = centerlines(u, v)
probe = np.linspace(0.05, 0.95, 37)
u_ref_p = np.interp(probe, y_ref, u_ref)

errors = []
for N in grids:
    u, v, _, _ = solve(N, Re, verbose=False)
    y, u_c, _, _ = centerlines(u, v)
    e = np.sqrt(np.mean((np.interp(probe, y, u_c) - u_ref_p) ** 2))
    errors.append(e)
    print(f"N = {N:4d}   L2 error = {e:.3e}")

h = 1.0 / np.array(grids)
orders = np.log(np.array(errors[:-1]) / errors[1:]) / np.log(2)
print("observed order between successive grids:", np.round(orders, 2))

fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(h, errors, "o-", label="L2 error vs N=128")
ax.loglog(h, errors[0] * (h / h[0]) ** 2, "k--", label="slope 2")
ax.set(xlabel="h = 1/N", ylabel="error", title=f"Grid convergence, Re = {Re}")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.tight_layout()
fig.savefig("figures/convergence_Re100.png", dpi=150)
