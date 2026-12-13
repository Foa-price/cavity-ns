"""
2D incompressible Navier-Stokes solver for the lid-driven cavity.

Method
------
- Staggered (MAC) grid: u on vertical faces, v on horizontal faces, p at cell centres.
- Chorin projection method (fractional step):
    1. predictor : u* = u^n + dt * ( -(u.grad)u + (1/Re) lap(u) )   (explicit)
    2. Poisson   : lap(p) = div(u*) / dt                            (Neumann BC)
    3. corrector : u^{n+1} = u* - dt * grad(p)
- Second-order central differences in space, forward Euler in time.
- Time step limited by diffusion, convective CFL, and dt <= 2 nu / U^2.
- Poisson matrix factorised once (sparse LU), reused every step.

Domain [0,1]x[0,1], lid at y = 1 moves with u = 1, other walls no-slip.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def poisson_matrix(N, dx):
    """Neumann Laplacian on N x N cells, one value pinned to remove the null space."""
    e = np.ones(N)
    D = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], format="lil")
    D[0, 0] = D[-1, -1] = -1          # zero normal gradient at the walls
    I = sp.identity(N)
    A = (sp.kron(D, I) + sp.kron(I, D)).tolil() / dx**2
    A[0, :] = 0
    A[0, 0] = 1.0                      # pin p = 0 in one cell
    return spla.splu(A.tocsc())


def apply_bc(u, v, U_lid=1.0):
    """Velocity boundary conditions with ghost cells."""
    u[0, :] = 0.0                      # left wall
    u[-1, :] = 0.0                     # right wall
    u[:, 0] = -u[:, 1]                 # bottom: u = 0 on the wall
    u[:, -1] = 2 * U_lid - u[:, -2]    # top: u = U_lid on the wall
    v[:, 0] = 0.0                      # bottom wall
    v[:, -1] = 0.0                     # top wall
    v[0, :] = -v[1, :]                 # left: v = 0 on the wall
    v[-1, :] = -v[-2, :]               # right: v = 0 on the wall


def solve(N=64, Re=100.0, tol=1e-7, max_steps=200_000, cfl=0.5, verbose=True):
    """Integrate to steady state. Returns (u, v, p, info)."""
    dx = 1.0 / N
    nu = 1.0 / Re
    # diffusive limit, convective CFL limit, and the advection-diffusion limit
    # dt <= 2*nu/U^2 of forward Euler with central convection (binding at high Re)
    dt = cfl * min(0.25 * dx**2 / nu, dx, 2.0 * nu)

    u = np.zeros((N + 1, N + 2))   # x-faces  i = 0..N,   y-centres j = 0..N+1 (ghosts)
    v = np.zeros((N + 2, N + 1))   # x-centres i = 0..N+1 (ghosts), y-faces j = 0..N
    p = np.zeros((N, N))
    lu = poisson_matrix(N, dx)

    for step in range(1, max_steps + 1):
        apply_bc(u, v)
        un, vn = u.copy(), v.copy()

        # ---- predictor for u (interior faces i=1..N-1, j=1..N) ----
        ue = 0.5 * (u[2:, 1:-1] + u[1:-1, 1:-1])
        uw = 0.5 * (u[1:-1, 1:-1] + u[:-2, 1:-1])
        u_n = 0.5 * (u[1:-1, 1:-1] + u[1:-1, 2:])
        u_s = 0.5 * (u[1:-1, 1:-1] + u[1:-1, :-2])
        v_n = 0.5 * (v[1:-2, 1:] + v[2:-1, 1:])
        v_s = 0.5 * (v[1:-2, :-1] + v[2:-1, :-1])
        conv_u = (ue**2 - uw**2) / dx + (u_n * v_n - u_s * v_s) / dx
        lap_u = (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2]
                 - 4 * u[1:-1, 1:-1]) / dx**2

        # ---- predictor for v (interior faces i=1..N, j=1..N-1) ----
        v_n2 = 0.5 * (v[1:-1, 1:-1] + v[1:-1, 2:])
        v_s2 = 0.5 * (v[1:-1, 1:-1] + v[1:-1, :-2])
        u_e2 = 0.5 * (u[1:, 1:-2] + u[1:, 2:-1])
        u_w2 = 0.5 * (u[:-1, 1:-2] + u[:-1, 2:-1])
        v_e2 = 0.5 * (v[1:-1, 1:-1] + v[2:, 1:-1])
        v_w2 = 0.5 * (v[:-2, 1:-1] + v[1:-1, 1:-1])
        conv_v = (v_n2**2 - v_s2**2) / dx + (u_e2 * v_e2 - u_w2 * v_w2) / dx
        lap_v = (v[2:, 1:-1] + v[:-2, 1:-1] + v[1:-1, 2:] + v[1:-1, :-2]
                 - 4 * v[1:-1, 1:-1]) / dx**2

        u[1:-1, 1:-1] += dt * (-conv_u + nu * lap_u)
        v[1:-1, 1:-1] += dt * (-conv_v + nu * lap_v)

        # ---- pressure Poisson ----
        div = (u[1:, 1:-1] - u[:-1, 1:-1]) / dx + (v[1:-1, 1:] - v[1:-1, :-1]) / dx
        rhs = (div / dt).ravel()
        rhs[0] = 0.0
        p = lu.solve(rhs).reshape(N, N)

        # ---- corrector ----
        u[1:-1, 1:-1] -= dt * (p[1:, :] - p[:-1, :]) / dx
        v[1:-1, 1:-1] -= dt * (p[:, 1:] - p[:, :-1]) / dx

        change = max(np.abs(u - un).max(), np.abs(v - vn).max()) / dt
        if verbose and step % 2000 == 0:
            print(f"step {step:6d}  t = {step*dt:7.3f}  d|u|/dt = {change:.2e}")
        if change < tol:
            break

    apply_bc(u, v)
    div = (u[1:, 1:-1] - u[:-1, 1:-1]) / dx + (v[1:-1, 1:] - v[1:-1, :-1]) / dx
    info = dict(steps=step, dt=dt, residual=change, max_div=np.abs(div).max())
    if verbose:
        print(f"converged in {step} steps, max |div u| = {info['max_div']:.1e}")
    return u, v, p, info


def centerlines(u, v):
    """u(y) on x = 0.5 and v(x) on y = 0.5 (N must be even)."""
    N = u.shape[0] - 1
    dx = 1.0 / N
    yc = (np.arange(1, N + 1) - 0.5) * dx
    y = np.concatenate(([0.0], yc, [1.0]))
    u_c = np.concatenate(([0.0], u[N // 2, 1:-1], [1.0]))
    x = np.concatenate(([0.0], yc, [1.0]))
    v_c = np.concatenate(([0.0], v[1:-1, N // 2], [0.0]))
    return y, u_c, x, v_c


def cell_centre_velocity(u, v):
    uc = 0.5 * (u[1:, 1:-1] + u[:-1, 1:-1])
    vc = 0.5 * (v[1:-1, 1:] + v[1:-1, :-1])
    return uc, vc


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Lid-driven cavity solver")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--Re", type=float, default=100.0)
    a = ap.parse_args()
    u, v, p, info = solve(a.N, a.Re)
    np.savez(f"cavity_Re{int(a.Re)}_N{a.N}.npz", u=u, v=v, p=p)
