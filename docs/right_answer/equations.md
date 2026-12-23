# What should WAM2layers solve?

This page starts from the water balance, not from the code. The last section says where the code of `main` does something else.

## 1. Water

Two layers, `u` (upper) and `l` (lower). For layer *k*:

| symbol | meaning | unit |
|---|---|---|
| $S_k$ | water in the layer | kg m⁻² |
| $\mathbf F_k$ | horizontal water flux, integrated over the layer | kg m⁻¹ s⁻¹ |
| $F_v$ | net flux from upper to lower, positive downward | kg m⁻² s⁻¹ |
| $E, P$ | evaporation and precipitation, both ≥ 0 | kg m⁻² s⁻¹ |
| $r_k$ | what does not close in the input | kg m⁻² s⁻¹ |

$$\partial_t S_l + \nabla\cdot\mathbf F_l = +F_v + E - P_l + r_l, \qquad
  \partial_t S_u + \nabla\cdot\mathbf F_u = -F_v - P_u + r_u \tag{1}$$

Assumptions: evaporation enters the lower layer; precipitation takes water from both in proportion to what is there, $P_k = P\,S_k/S$; the residual is divided the same way, $r_k = r\,S_k/S$. With the last one, (1) has two unknowns, $F_v$ and $r = r_u + r_l$, and they follow from the input. So the vertical flux **always closes the difference between the layers, and never the column**. $r$ is the part it can't hide.

## 2. Tracers, forward

Tagged water $m_k = \rho_k S_k$ (kg m⁻²), with $\rho_k$ the tagged fraction, 0 to 1. Each layer is well mixed: any water that leaves has fraction $\rho_k$. The gross flux across the interface is larger than the net flux: $D = F_v^+ + k_v|F_v|$ down and $U = F_v^- + k_v|F_v|$ up, with $k_v$ = `kvf`, a parameter without a derivation. With $T$ the tagging mask:

$$\partial_t m_l + \nabla\cdot(\rho_l\mathbf F_l) = D\rho_u - U\rho_l + T E - P_l\rho_l + [r_l]\tag{2}$$

and the same for `u` without $E$. The term $[r_l]$ needs a choice, because we don't know what water the residual is:

- **conserve**: $[r]=0$. Tagged mass is conserved, the residual dilutes or concentrates it. This is `main`.
- **scale**: $[r]=r\rho$. The residual leaves the fraction alone.
- **unknown**: $[r]=-r^-\rho$. What appears is untagged water of unknown origin, what disappears takes tagged water along.

With (1), the fraction follows the flow: $S_l(\partial_t\rho_l + \mathbf v_l\cdot\nabla\rho_l) = D(\rho_u-\rho_l) + E(T-\rho_l) + \dots$ with $\mathbf v = \mathbf F/S$. Rain does not change the fraction.

## 3. Tracers, backward

Backward tracking asks: which part $\lambda_k(x,t)$ of the water at $(x,t)$ will fall as tagged rain? That is the adjoint of (2). With time $\tau$ running backward:

$$S_l(\partial_\tau\lambda_l - \mathbf v_l\cdot\nabla\lambda_l) = U(\lambda_u-\lambda_l) + P_l(T-\lambda_l) + \{r\} \tag{3}$$

and the evaporation that becomes tagged rain is $E\lambda_l$. In flux form, with $m=\lambda S$, this is the forward equation with all fluxes reversed: $P T$ comes in, $E\lambda_l$ goes out. $\{r\}$ is $+r\lambda$ for *conserve*, 0 for *scale* and $-r^-\lambda$ for *unknown*.

Consequences that can be tested:
- **Bounds.** For *scale* and *unknown*, $0\le\rho,\lambda\le1$ always. For *conserve* it isn't true: where the input loses water ($r<0$ forward, $r>0$ backward), the fraction can rise above 1, and the code has to clip.
- **Duality.** For *scale* and *unknown*, the evaporation of A that rains out in B is the same forward and backward. For *conserve* it is not, unless $r=0$.
- **Uniform state.** If all water is tagged and stays tagged, $\rho=1$ must remain 1.

## 4. Parcels

Equation (3) is also the equation of a random walk: a parcel moves with $-\mathbf v_k$, jumps from lower to upper at rate $D/S_l$ and from upper to lower at rate $U/S_u$, and loses weight to evaporation at rate $E/S_l$ in the lower layer. This has no grid diffusion, but sampling noise.

## 5. From fields to a grid

The input is known at cell centres, every hour. All of the following share one reading of it, so that they have the same exact solution:
- flux through a cell face: the mean of the two neighbours times the length of the face; within a cell it changes linearly from face to face;
- $S$, $E$, $P$ and $F_v$ are constant within a cell;
- $S$ and $\mathbf F$ change linearly in time between two hours.

A finer grid then divides cells without changing the flow, the divergence or $F_v$. Whatever changes is an error of the scheme. This reading is itself an approximation (the "input" part of the error budget).

## 6. Where `main` solves something else

| in `main` | consequence |
|---|---|
| `calculate_fz` divides $E$ and $P$ by the cell area | $F_v$ is that of (1) with $E=P=0$: evaporation has to go up too slowly |
| `stabilize_fluxes` limits $\lvert F_x\rvert\Delta t/\Delta x+\lvert F_y\rvert\Delta t/\Delta y$ to $S/2$ | strong wind blows slower than it does, depending on time step and resolution |
| $\lvert F_v\rvert\Delta t\le \min(S_u,S_l)/(k_v+1)$ | the layers no longer balance where this acts |
| donor cell scheme | adds diffusion $K=\tfrac12\lvert v\rvert\Delta x(1-C)$ with $C=\lvert v\rvert\Delta t/\Delta x$ |
| all terms in one forward Euler step | first order in time |
| $\rho$ is cut off at 1; excess goes to the other layer, what still doesn't fit is lost | not in the equations; needed because of the choice *conserve* and of the limits above |
| $E$ and $P$ of hour $(t-1,t)$ are used as values *at* $t$ | half an hour too late, and smeared over two hours |
| a degree is 111 089.56 m, but the area uses a radius of 6371 km (111 194.93 m) | transport 0.1% too slow |
