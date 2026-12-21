# Radial s-wave Reduction

Use this reference when a 2D continuum k.p model is rotationally invariant and the order parameter is s-wave, so every self-consistent quantity depends only on `k = |k|`.

## Radial kmesh

Represent momenta by nonnegative radial points:

```text
k_i in [0, kmax]
```

Store `kmesh` as radial magnitudes only. It is not a signed one-dimensional Brillouin-zone mesh and not a two-dimensional Cartesian grid.

For angle-independent functions,

```text
int d^2k/(2 pi)^2 f(k)
= int_0^inf k dk/(2 pi) f(k)
~= sum_i w_i k_i/(2 pi) f(k_i)
```

where `w_i` are radial quadrature weights, often trapezoidal weights.

## Angular-Averaged Interaction

For interactions depending on momentum transfer,

```text
q(k,k',theta) = sqrt(k^2 + k'^2 - 2 k k' cos(theta))
```

Use one of these equivalent conventions and document which one is used:

```text
W_avg(k,k') = (1/2 pi) int_0^{2 pi} dtheta V(q)
H_F(k_i) = - sum_j [w_j k_j/(2 pi)] W_avg(k_i,k_j) rho(k_j)
```

or

```text
W_int(k,k') = int_0^{2 pi} dtheta V(q)
H_F(k_i) = - sum_j [w_j k_j/(2 pi)^2] W_int(k_i,k_j) rho(k_j)
```

Do not mix these normalizations.

## q=0

Treat `q=0` from the physical interaction:

- For gate-screened Coulomb interactions, use the finite screened limit if it exists.
- For unscreened neutralized calculations, set `q=0` consistently with the chosen background or Hartree subtraction.
- Record the `q=0` rule in output metadata.

## Validation

- Check radial weights by integrating a known function.
- Increase `nk`, `kmax`, and angular quadrature independently.
- In BCS-like regimes with a Fermi ring, monitor whether `min_k` observables move when `nk` changes.
- Keep raw gap/order arrays separate from smoothed display arrays used only for plots.
