# Theory

The equations implemented in WAM2layers v3 are described in detail in
[this manuscript](https://doi.org/10.5194/gmd-18-4335-2025). Below, we
provide a brief summary of the main principle.

Considering the schematic illustration below, forward- and backward tracking can
be formulated respectively as:

```{math}
\begin{align}
s_{t+1}=s_t & + F_{we,w}\ast s_{t,w} - F_{we,e}\ast s_t + F_{ew,e}\ast s_{t,e} - F_{ew,w}\ast s_t \\
            & + F_{ns,n}\ast s_{t,n} - F_{ns,s}\ast s_t + F_{sn,s}\ast s_{t,s} - F_{sn,n}\ast s_t \\
            & + F_{ul,u}\ast s_{t,u} - F_{ul,l}\ast s_t + F_{lu,l}\ast s_{t,l} - F_{lu,u}\ast s_t \\
            & + E - P
\end{align}
```

```{math}
\begin{align}
s_{t-1}=s_t & + F_{we,e}\ast s_{t,e} - F_{we,w}\ast s_t + F_{ew,w}\ast s_{t,w} - F_{ew,e}\ast s_t \\
            & + F_{ns,s}\ast s_{t,s} - F_{ns,n}\ast s_t + F_{sn,n}\ast s_{t,n} - F_{sn,s}\ast s_t \\
            & + F_{ul,l}\ast s_{t,l} - F_{ul,u}\ast s_t + F_{lu,u}\ast s_{t,u} - F_{lu,l}\ast s_t \\
            & - E + P
\end{align}
```

where $F$ are (total) moisture fluxes and $s$ represents the amount
of tracked relative to total moisture in the grid cells. The vertical fluxes,
denoted by underscript $u$ and $l$, are not illustrated, but they
follow the same systematic as the horizontal fluxes. Note that all fluxes are by
definition positive; this is needed because moisture flux is scaled with the
relative amount of tracked moisture in the grid cells where it originates from.

![Illustration of discretization scheme](_static/illustration_horizontal_fluxes.png)

In WAM2Layers code, these equations are solved for one upper and one lower layer
(such that only two of the 4 vertical transport terms are relevant for each
layer). The evaporation term is used for the lower layer only, while the
precipitation contribution is distributed across the two layers.

Solving these equations on a grid also smears out the moisture a little. The page about
[numerical diffusion](./numerical_diffusion.md) shows how much, and the page about
[other numerical schemes](./numerical_schemes.md) shows how to reduce it (experimental).

## The vertical flux with any number of layers

The vertical flux between the layers is not an input: it is what closes the moisture
balance of each layer. Section 4.1 of the
[v3 paper](https://doi.org/10.5194/gmd-18-4335-2025) derives it for two layers. Its
equations 20, 21, 23 and 24 hold for any number of layers; only 22 and 25 are written
for two. Here is the general case, as `calculate_fz` in `model/vertical.py` computes it.

Number the layers $k = 1, \dots, L$ from the bottom up (the paper counts from the top).
$F_{k+1/2}$ is the flux through the top of layer $k$, in kg/s, positive downward, so
it flows into layer $k$ and out of layer $k + 1$. Nothing passes the surface and the
top of the atmosphere: $F_{1/2} = F_{L+1/2} = 0$. The balance of layer $k$ (equation
20 of the paper) is

$$
\frac{S_k^{t+1} - S_k^t}{\Delta t} + \frac{\nabla \cdot F_{h,k}}{A}
= \frac{F_{k+1/2} - F_{k-1/2}}{A} + \delta_{k1} E - \frac{S_k}{S_T} P + \epsilon_k,
$$

with $S_k$ the moisture in the layer, $S_T$ the total of the column, $A$ the area of
the cell, $\nabla \cdot F_{h,k}$ the net horizontal outflow, $E$ evaporation (into the
bottom layer only), $P$ rain (from each layer in proportion to its moisture), and
$\epsilon_k$ an error term for inconsistencies in the data. Everything except the
vertical flux and the error is known. Collect it in a residual (equation 21):

$$
R_k = \frac{S_k^{t+1} - S_k^t}{\Delta t} + \frac{\nabla \cdot F_{h,k}}{A}
- \delta_{k1} E + \frac{S_k}{S_T} P = \frac{F_{k+1/2} - F_{k-1/2}}{A} + \epsilon_k.
$$

Summed over all layers, the vertical fluxes cancel, so the total error is the total
residual, $\epsilon_T = R_T$. As in the paper (equations 23 and 24), the error is
divided over the layers in proportion to their moisture:
$\epsilon_k = R_T S_k / S_T$. Summing the residuals of the layers $1$ to $m$, the
fluxes in between cancel too, and what is left is the flux through the top of layer
$m$:

$$
\frac{F_{m+1/2}}{A} = \sum_{k=1}^{m} \left( R_k - R_T \frac{S_k}{S_T} \right),
\qquad m = 1, \dots, L - 1.
$$

So the flux through an interface is what the layers below it gain, beyond what the
other terms explain. With two layers and $m = 1$, this is equation 25 of the paper. In
the code it is a cumulative sum, over the layers from the bottom up, of the residuals
minus the errors.

Two choices are left open by the equations. The rain is divided by the moisture halfway
the timestep, $(S^t + S^{t+1}) / 2$, because the rain is taken halfway as well. The
error is divided by the moisture at the end, $S^{t+1}$, because equation 20 has the
error at $t + 1$. Both are as in WAM2layers v3.

### The limit on the vertical flux

Besides the net flux $F$, the tracked moisture also mixes between two layers, with a
gross flux of $k_{vf} |F|$ in both directions (equation 8 of the paper). So in one
timestep, the layer that the net flux comes from loses up to $(1 + k_{vf}) |F| \Delta t$
through that interface, and the other layer up to $k_{vf} |F| \Delta t$. A layer must
not lose more than it holds, so the flux is limited:

$$
|F_{m+1/2}| \Delta t \le \frac{A}{1 + k_{vf}}
\min\left( \frac{\bar S_m}{n_m}, \frac{\bar S_{m+1}}{n_{m+1}} \right),
$$

with $\bar S$ the moisture halfway the timestep, and $n = 1$ for the bottom and the top
layer and $n = 2$ for the layers in between. A layer in between can lose moisture
through its top and its bottom at the same time, so it offers each side half. With two
layers this is the limit of WAM2layers v3. Without the halves, thin layers in a run with
ten layers lost more than they held, and the tracking made up the difference
(`trailblaze/FINDINGS.md`, round 4).

The limit takes $1 + k_{vf}$ for both sides, although the layer that the net flux goes
to only loses $k_{vf} |F| \Delta t$. That is stricter than needed (by 3/4 for the
default $k_{vf} = 3$), but it doesn't depend on the direction of the flux. Where the
limit applies, the moisture balance is no longer closed by the vertical flux, and the
difference ends up in the error. The limit also doesn't take the horizontal outflow of
the same layer into account; the paper (section 4.3) mentions that the limits are not
entirely strict when both are large.

## Sensitivity analysis time and vertical resolution
In WAM2layers (and in most other moisture tracking mdodels) several settings are
optional regarding resolutions in time and space.
We recommend to at least critically think about these settings
in the light of your research question rather than just applying the default
values from the config file. A recommended sensitivity study is [this
thesis](http://resolver.tudelft.nl/uuid:b6b356f1-d182-4877-b228-32541574a159),
for which the underlying data can be found
[here](https://doi.org/10.4121/8491b1ea-9964-4db6-9c64-93382945eb24).
