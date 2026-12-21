# Validation Checklist

Run these checks for every new folded plane-wave adapter and after porting code.

## Matrix and Basis Checks

- `H0(k)` has shape `(dim, dim)` and is Hermitian.
- `np.linalg.eigh` passes a small Hermitian-matrix sanity check for normalized
  eigenvectors in the active Python environment.
- `dim = num_G * internal_dim`.
- If using `hex_g_list`, confirm the input primitives are the 60-degree pair; for triangular direct primitives whose reciprocal pair is 120 degrees, use `g1=b1`, `g2=-b2`.
- For the template identity-internal-vertex case, each `T_Q` has shape `(dim, dim)` and maps only identical internal indices.
- `T_Q` obeys the declared `G -> G + Q` convention on representative G vectors.
- If a model uses a nontrivial internal density vertex `Gamma`, validate `Gamma` instead of treating `T_Q` as the full charge vertex.
- Seed densities or order matrices are Hermitian and have the solver density convention.

## Density Convention Checks

- Build density as `rho = U occ U^\dagger`.
- Verify `rho @ u = u` for occupied eigenvectors.
- Check `sum_k Tr rho(k)` equals `num_k * filling`.
- Check `n_Q=0 = sum_k Tr rho(k)` when `T_0` is the identity translation.
- Run the analytic Fourier-sign test: for `( |0> + exp(i phi)|Q> ) / sqrt(2)`, verify `n_Q=exp(-i phi)/2`, so `n_Q` multiplies `exp(-i Q.r)`.

## Noninteracting Checks

- In the noninteracting limit, verify
  `sum_k Tr[rho(k) H0(k)] == sum_occ epsilon`.
- Check the chemical potential and occupation count for degenerate fillings.
- With zero Coulomb, one SCF update should reproduce the noninteracting density up to seed/mixing choices.

## Interaction Checks

- Hartree, Fock, and `H_MF` are Hermitian after construction.
- `q=0` Coulomb handling is explicit: zero, neutralized, finite capacitor, or model-specific.
- The report states whether weights are explicit or absorbed.
- Energy is recomputed from the final physical density before ranking seeds.
- For an FL seed diagonal in G, verify the Hartree term vanishes when `V(q=0)=0`.
- If using `make_hartree_sparse` or `make_fock_sparse`, compare against dense
  `make_hartree` and `make_fock` on a small system and record max absolute
  differences for Hartree, Fock, and `n_Q`.

## Mesh and Cutoff Checks

- Repeat at least one point with a larger G cutoff or finer kmesh.
- Monitor order magnitudes and energy differences, not just convergence flags.
- Keep raw density/order observables separate from interpolated plots.
