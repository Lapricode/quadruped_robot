# Quadruped trajectory optimization: implementation report

## 1. Problem formulation

Both `main.py` and `testing.py` solve a feasibility trajectory optimization problem for a quadruped robot described by single rigid-body dynamics (SRBD). The objective is intentionally zero:

$$ \min_{x,u} 0 \quad \text{subject to the constraints below.} $$

The decision variables are the states and control forces at the knot points:

$$ x = \{x_k\}_{k=0}^{K-1}, \qquad u = \{u_k\}_{k=0}^{K-2}, $$

with

$$ x_k = [p^{T},\ \dot p^{T},\ q^{T},\ \omega^{T},\ p_1^{T},\ p_2^{T},\ p_3^{T},\ p_4^{T}]^{T} \in \mathbb{R}^{25}, \qquad u_k \in \mathbb{R}^{12}. $$

Therefore

$$ \dim(x) = 25K + 12(K-1), \qquad K = \operatorname{round}(t_f/dt)+1. $$

The body quaternion is $q=[q_w,q_x,q_y,q_z]^T$ and $R(q)$ is the corresponding body-to-world rotation matrix. The legs are modeled as point contacts with friction cones.

## 2. Dynamics

The net force and torque acting on the body are

$$ F = \sum_{i=1}^{4} f_i - mg e_z, \qquad \tau = \sum_{i=1}^{4} (p_i-p)\times f_i, $$

where $f_i\in\mathbb{R}^3$ is the force applied by foot $i$ and only feet in contact contribute nonzero forces. The SRBD equations are

$$ \ddot p = \frac{F}{m}, $$

$$ \dot q = \frac{1}{2} L(q) \begin{bmatrix}0 \\ \omega\end{bmatrix}, $$

$$ \dot\omega = I^{-1}\left(R(q)^T\tau - \omega\times(I\omega)\right). $$

The body dynamics derivative is appended with zero foot-position derivatives in the integrators, because feet positions are optimization variables whose ODE right-hand side is zero.

For Euler integration, the dynamics equality constraint at knot $k$ is

$$ c_k^{dyn} = x_{k+1}^{body} - \left(x_k^{body} + dt\, f(x_k,u_k,c_k)\right) = 0. $$

Its analytic Jacobian blocks are

$$ \frac{\partial c_k^{dyn}}{\partial x_k} = -E - dt\,\frac{\partial f}{\partial x_k}, \qquad \frac{\partial c_k^{dyn}}{\partial x_{k+1}} = E, \qquad \frac{\partial c_k^{dyn}}{\partial u_k} = -dt\,\frac{\partial f}{\partial u_k}, $$

where $E=[I_{13}\ 0_{13\times 12}]$.

The optional Runge-Kutta 4 integrator in `testing.py` remains available but is disabled by default. It uses the stage derivatives $k_1,\dots,k_4$ and the exact chain-rule Jacobians

$$ A = I + \frac{dt}{6}(A_1+2A_2+2A_3+A_4), \qquad B = \frac{dt}{6}(B_1+2B_2+2B_3+B_4). $$

## 3. Constraints

### 3.1 Contact feet

When foot $i$ is in contact at knots $k$ and $k+1$, its horizontal position is fixed:

$$ [p_{i,x}^{k+1},p_{i,y}^{k+1}]^T - [p_{i,x}^{k},p_{i,y}^{k}]^T = 0. $$

Contact feet also have $z=0$ lower and upper variable bounds. Swing forces are fixed to zero through variable bounds. There is no control variable at the final knot, so friction and force-bound constraints are now skipped for $k=K-1$.

### 3.2 Quaternion normalization

$$ q_k^T q_k - 1 = 0, \qquad \frac{\partial}{\partial q_k}(q_k^Tq_k-1)=2q_k^T. $$

### 3.3 Friction cones

For each contact force with $k<K-1$:

$$ f_x - \mu f_z \le 0,\quad -f_x - \mu f_z \le 0,\quad f_y - \mu f_z \le 0,\quad -f_y - \mu f_z \le 0. $$

The Jacobian with respect to $[f_x,f_y,f_z]^T$ is constant:

$$ \begin{bmatrix}1&0&-\mu\\-1&0&-\mu\\0&1&-\mu\\0&-1&-\mu\end{bmatrix}. $$

### 3.4 Leg bounds

Let $\rho_i^k = p_i^k - p^k$. The body-frame leg displacement is

$$ d_i^k = R(q_k)^T \rho_i^k, $$

with componentwise bounds

$$ d_{i,min} \le d_i^k \le d_{i,max}. $$

Its Jacobian blocks are

$$ \frac{\partial d_i^k}{\partial p^k}=-R(q_k)^T, \qquad \frac{\partial d_i^k}{\partial p_i^k}=R(q_k)^T, \qquad \frac{\partial d_i^k}{\partial q_k}=\frac{\partial R(q_k)^T\rho_i^k}{\partial q_k}. $$

`testing.py` also contains an optional leg-length equality constraint

$$ \|p + R(q)r_i - p_i\|^2 - h^2 = 0, $$

kept disabled by default to preserve current behavior.

## 4. Correctness fixes

The following issues were corrected in both files where applicable:

- `fi = u` was an alias into the IPOPT decision vector. Dynamics callbacks were zeroing swing forces in-place, corrupting `x`. It is now `fi = u.copy()`.
- The angular part of `dynamics_du` did not zero derivatives with respect to swing-foot forces. Those columns are now multiplied by the contact indicator.
- Contact at the final knot previously referenced the nonexistent control $u_{K-1}$. Friction constraints, force bounds, and their Jacobians now skip $k=K-1$, while the foot-height bound remains.
- NumPy 2 scalar conversions such as `float(q.T @ q)` and `float(t.T @ u)` were replaced by vectorized/index-based expressions and `.item()`.
- `dRt_dq` had sign errors. It is now derived from the verified $R^T$ derivative using $R(q)^T=R(q^{-1})$:

$$ \frac{\partial R(q)t}{\partial q} = \frac{\partial R(q^{-1})t}{\partial q^{-1}}\bigg|_{q^{-1}} \operatorname{diag}(1,-1,-1,-1). $$

- RK4 stage derivatives previously propagated the initial foot position instead of zero. Both the integrator and its Jacobians were corrected.
- The GUI bounds-change handler now redraws the model after updating leg-bound margins in `testing.py`.
- The affine reset transforms are inverted analytically instead of calling `np.linalg.inv` on every GUI update.

## 5. Implementation optimizations

### 5.1 Sparse exact Jacobian

IPOPT is given an exact sparse Jacobian through the cyipopt `Problem` interface:

- `jacobianstructure()` returns cached COO arrays `(rows, cols)`.
- `jacobian(x)` returns a reusable 1-D value array aligned with those arrays.
- The pattern is built once in `build_jacobian_structure()` from the known block locations.
- A key map `row * n + col` and `np.searchsorted` precompute flat indices for every block.
- Constant blocks (foot fixation and friction cones) are filled once.
- Only dynamics, quaternion, and leg-bound blocks are recomputed at each callback.

This removes the dense $(m\times n)$ Jacobian allocation and avoids writing structural zeros.

### 5.2 Vectorized constraints

Constraint assembly now uses 2-D/3-D NumPy arrays:

- states reshape to $(K,25)$;
- forces reshape to $(n_c,3)$;
- quaternion norms use `np.einsum('ij,ij->i', q, q)`;
- leg bounds use `np.einsum('kji,kfj->kfi', R, p_i-p)`;
- friction rows are produced by one `np.stack(...)`.

The dynamics loop remains because it calls the shared nonlinear dynamics function, but it no longer performs repeated scalar conversions or dense Jacobian writes.

### 5.3 Cached algebra

- `inv_I` is computed once before optimization instead of three times per knot per callback.
- $I_{13}$, $I_{13\times25}$, contact pairs, friction pairs, variable indices, and Jacobian index arrays are precomputed.
- The GUI reset-transform inverse is analytic.

## 6. Validation

Finite-difference checks were used because `cyipopt` is not installed in the current environment; no end-to-end solve was attempted. Representative results:

- `dRTt_dq` and corrected `dRt_dq`: maximum error $\approx 10^{-10}$.
- Dynamics $\partial f/\partial u$ with swing contact mask: maximum error $\approx 5.6\times10^{-10}$.
- RK4 Jacobians: $A$ error $\approx 9.9\times10^{-11}$, $B$ error $\approx 1.5\times10^{-11}$.
- Sparse Jacobian vs finite differences of all constraints:
  - `main.py`: $\approx 5.8\times10^{-10}$;
  - `testing.py` Euler/RK4: $\approx 3.7\times10^{-10}$;
  - `testing.py` with optional leg-length constraints: $\approx 2.5\times10^{-9}$.
- UI transform inverse error: $0$ (exact $4\times4$ analytic inverse).

Callback benchmark with $K=21$, $795$ constraints, $765$ variables, and $16440$ nonzeros (dummy dynamics for an exact old/new comparison):

| Callback | Original dense | New sparse/vectorized |
|---|---:|---:|
| `constraints` | 2.19 ms | 0.66 ms |
| `jacobian` | 3.06 ms | 1.54 ms |

With the real SRBD dynamics callbacks, the measured times were about 3.99 ms to 2.89 ms for `constraints` and 9.69 ms to 7.02 ms for `jacobian`; the remaining time is dominated by the nonlinear dynamics and its analytic derivatives.

## 7. Files changed

- `/home/lapri/quadruped_robot/main.py`: correctness fixes, vectorized constraints, sparse Jacobian callbacks.
- `/home/lapri/quadruped_robot/testing.py`: same fixes plus corrected optional RK4 and leg-length paths.
- `/home/lapri/quadruped_robot/report.md`: this report.
