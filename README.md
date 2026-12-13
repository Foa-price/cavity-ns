# Lid-driven cavity: 2D incompressible Navier–Stokes solver

A compact finite-difference solver for the classic lid-driven cavity benchmark,
validated against Ghia, Ghia & Shin (1982) and verified by a grid convergence study.

![validation](figures/validation_Re100.png)

## Problem

Incompressible Navier–Stokes equations in non-dimensional form on $\Omega = [0,1]^2$:

$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \frac{1}{Re}\nabla^2 \mathbf{u},
\qquad \nabla\cdot\mathbf{u} = 0
$$

Boundary conditions: $\mathbf{u} = (1, 0)$ on the lid $y = 1$, no-slip $\mathbf{u} = 0$ on the other walls.

## Numerical method

| Component | Choice |
|---|---|
| Grid | Staggered MAC grid (u, v on faces, p at cell centres): no pressure checkerboarding |
| Time integration | Chorin projection method, explicit forward Euler |
| Space | Second-order central differences (convection in conservative form) |
| Pressure | Poisson equation with Neumann BC, sparse LU factorised once and reused |
| Time step | $\Delta t = 0.5\,\min\left(\tfrac{Re\,h^2}{4},\ h,\ \tfrac{2}{Re}\right)$ (diffusive, CFL and advection–diffusion limits) |

Projection step:

1. $\mathbf{u}^* = \mathbf{u}^n + \Delta t\left[-(\mathbf{u}^n\cdot\nabla)\mathbf{u}^n + \tfrac{1}{Re}\nabla^2\mathbf{u}^n\right]$
2. $\nabla^2 p^{n+1} = \tfrac{1}{\Delta t}\nabla\cdot\mathbf{u}^*$
3. $\mathbf{u}^{n+1} = \mathbf{u}^* - \Delta t\,\nabla p^{n+1}$

The final field is divergence-free to machine precision ($\max|\nabla\cdot\mathbf{u}| \sim 10^{-13}$).

## Results (Re = 100, N = 64)

- Maximum deviation from Ghia et al.: **0.004** for $u(y)$, **0.009** for $v(x)$.
- Primary vortex centre at about (0.617, 0.734), matching Ghia's (0.6172, 0.7344).
- Secondary corner vortices are resolved in both bottom corners.

![streamlines](figures/streamlines_Re100.png)

## Results (Re = 1000, N = 128)

At Re = 1000 the explicit scheme needs a third time-step limit. Forward Euler with
central convection is stable only if $\Delta t \le 2\nu / U^2 = 2/Re$; at Re = 100 this
bound is inactive, at Re = 1000 it is the binding one ($\Delta t = 10^{-3}$).

- Maximum deviation from Ghia et al.: **0.003** for $u(y)$, **0.012** for $v(x)$.
- Primary vortex centre at about (0.527, 0.563), against Ghia's (0.5313, 0.5625).
- Steady state ($\max|\partial_t \mathbf{u}| < 10^{-6}$) reached at $t \approx 112$
  after about 112 000 steps (about 4 min on a 2-core CPU).

![validation Re=1000](figures/validation_Re1000.svg)

## Grid convergence

Each grid is compared with a fine reference solution (N = 128) along $x = 0.5$:

| N | L2 error |
|---|---|
| 16 | 1.13e-2 |
| 32 | 3.07e-3 |
| 64 | 5.89e-4 |

Observed order is about **2**, consistent with the second-order spatial discretisation.

![convergence](figures/convergence_Re100.png)

## Usage

```bash
pip install -r requirements.txt
python cavity.py --N 64 --Re 100   # solve and save fields to .npz
python validate.py                 # Re = 100: comparison with Ghia + streamlines
python validate.py --Re 1000 --N 128 --tol 1e-6 --fmt svg   # Re = 1000 (~4 min)
python convergence.py              # grid convergence study (~2 min)
```

## Roadmap

- [x] Re = 1000 validation (Ghia Tables I–II)
- [ ] Re = 400 validation
- [ ] Semi-implicit diffusion (Crank–Nicolson) to relax the time-step limit
- [ ] Upwind / QUICK convection for higher Re
- [ ] Iterative Poisson solver (conjugate gradient, multigrid) and performance comparison
- [ ] Comparison with an OpenFOAM `icoFoam` run of the same case

## Reference

U. Ghia, K. N. Ghia, C. T. Shin. *High-Re solutions for incompressible flow using the
Navier–Stokes equations and a multigrid method.* J. Comput. Phys. 48 (1982) 387–411.
