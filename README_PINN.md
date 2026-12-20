# Physics-Informed Neural Networks (PyTorch)

Two PINNs that solve PDEs from the physics residual alone (no labelled solution data):

| Notebook | PDE | Domain | Reference used for the error |
|---|---|---|---|
| `1D_heatEquation_fixed.ipynb` | Heat: u_t = α u_xx (α = 0.1) | x,t ∈ [0,1] | Exact: sin(πx)·exp(−απ²t) |
| `burgers_equation_PINN_fixed.ipynb` | Viscous Burgers: u_t + u u_x = ν u_xx (ν = 0.01/π) | x ∈ [−1,1], t ∈ [0,1] | Exact Cole–Hopf solution (numerical quadrature) |

## Method
The network maps (x, t) → u. The loss is `L = L_PDE + L_IC + L_BC`, where
`L_PDE` is the mean squared PDE residual at random collocation points (derivatives by automatic differentiation),
`L_IC` the initial-condition mismatch at t = 0, and `L_BC` the boundary mismatch at the domain edges.
Heat: Adam. Burgers: Adam followed by L-BFGS.

## Results (single run, seed 0)
| Problem | Relative L² error | Max abs. error |
|---|---|---|
| Heat | **<fill in from your run>** | <fill in> |
| Burgers | **<fill in from your run>** | <fill in> |

Plots: `heat_pinn_result.png`, `burgers_pinn_result.png`, `burgers_pinn_slices.png`.

## Limitations
- Burgers has a sharp shock at x = 0 for t → 1; the largest errors concentrate there.
- Results come from a single random seed; no hyperparameter search was done.

## Run
`pip install torch numpy matplotlib`, then run either notebook top to bottom.
