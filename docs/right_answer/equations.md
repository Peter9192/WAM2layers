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

- **surroundings**: $[r]=r\rho$. It has the same composition as the water it joins or leaves. The fraction doesn't notice, the tagged amount does.
- **untagged**: $[r]=0$. It isn't tagged. The tagged amount doesn't notice, but the fraction is diluted or concentrated. This is forward tracking in `main`.
- **unknown**: $[r]=-r^-\rho$. What appears is not tagged, what disappears takes tagged water along. This counts all noise in the balance as exchange with an unknown source, so it is an upper limit.

With (1), the fraction follows the flow: $S_l(\partial_t\rho_l + \mathbf v_l\cdot\nabla\rho_l) = D(\rho_u-\rho_l) + E(T-\rho_l) + \dots$ with $\mathbf v = \mathbf F/S$. Rain does not change the fraction.

## 3. Tracers, backward

Backward tracking asks: which part $\lambda_k(x,t)$ of the water at $(x,t)$ will fall as tagged rain? That is the adjoint of (2). With time $\tau$ running backward:

$$S_l(\partial_\tau\lambda_l - \mathbf v_l\cdot\nabla\lambda_l) = U(\lambda_u-\lambda_l) + P_l(T-\lambda_l) + \{r\} \tag{3}$$

and the evaporation that becomes tagged rain is $E\lambda_l$. In flux form, with $m=\lambda S$, this is the forward equation with all fluxes reversed: $P_kT$ comes in, $E\lambda_l$ goes out. The adjoint of the three choices is $\{r\} = +r\lambda$ for *surroundings* (now the tagged *amount* doesn't notice), $0$ for *untagged* (now the *fraction* doesn't notice), and $-r^-\lambda$ for *unknown*.

**`main` conserves the tagged amount in both directions. That is *untagged* forward, but *surroundings* backward: these are not each other's mirror image.**

Consequences that can be tested:
- **Duality.** With the same choice, the evaporation of A that rains out in B is the same forward and backward.
- **Bounds.** $0\le\rho\le1$ for *surroundings* and *unknown*, not for *untagged*. $0\le\lambda\le1$ for *untagged* and *unknown*. For *surroundings* $\lambda$ can be above 1, and that is right: if the analysis adds water on the way, 1 kg here can become more than 1 kg of rain. So cutting off at 1 is not part of the equations.
- **Uniform state.** If all water is tagged and stays tagged, the fraction remains 1 if the residual doesn't change it.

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
| $\rho$ is cut off at 1; excess goes to the other layer, what still doesn't fit is lost | not in the equations, see section 3 |
| $E$ and $P$ of hour $(t-1,t)$ are used as values *at* $t$ | half an hour too late, and smeared over two hours |
| a degree is 111 089.56 m, but the area uses a radius of 6371 km (111 194.93 m) | transport 0.1% too slow |

## 7. What we expect from the comparison with parcels

Written before the first comparison on Eiffel. Parcels and the better scheme solve the same equations, with the same reading of the input, so:
- The part of the rain with a known source, and the part from land, should agree within 0.3 percentage point (sampling noise with 2 million parcels is far below that).
- The patterns differ by the numerical diffusion that is left in the third-order scheme and by sampling noise. The donor cell scheme differs about 4.5% from the third-order one; the third-order scheme should be at least three times closer to the parcels than donor cell is.
- If we divide the grid cells, the third-order scheme and the donor cell scheme should both come closer to the parcels, the last one at first order.
- If this isn't the case, one of the two is wrong, or section 5 is.

**Result:** as expected, except that the comparison was made with other names for the choices about the residual (see `REPORT.md`). Source found and rain from land differ 0.05 and 0.08 percentage point; the third-order scheme is 0.9% from the parcels, of which 0.5% is sampling noise, and donor cell 5.0%.
