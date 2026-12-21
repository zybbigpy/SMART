# Interaction Builder

## Canonical construction

Represent microscopic density vertices by

```text
Gamma[A,Q,mu,nu].
```

Construct direct and cross-momentum form factors:

```text
Fd[k,Q,A,a,b] = <psi[k,a]|Gamma[A,Q]|psi[k,b]>
X[k,p,Q,A,a,d] = <psi[k,a]|Gamma[A,Q]|psi[p,d]>.
```

For channel couplings `VD[Q,A,B]` and `VX[Q,k,p,A,B]`, the bundled builder produces

```text
KH[k,p,a,b,c,d]
  = sum[Q,A,B] VD[Q,A,B] Fd[k,Q,A,a,b] Fd[p,Q,B,d,c]^*

KF[k,p,a,b,c,d]
  = sum[Q,A,B] VX[Q,k,p,A,B] X[k,p,Q,A,a,d] X[k,p,Q,B,b,c]^*.
```

This ordering makes the Hartree and Fock self-energies use the same contraction. The solver applies the exchange minus sign.

## Exchange momentum-axis contract

Treat the order of `VX[Q,k,p,A,B]` as part of the builder API. It multiplies
the canonical form factor with the bra at `k` and ket at `p`; a transfer
formula by itself does not determine whether a legacy table already has this
orientation.

Before importing a legacy Fock interaction, inspect which momentum labels
appear on the conjugated and unconjugated wavefunctions. If the legacy form
factor has the bra at `p` and ket at `k`, transpose the two momentum axes of
its coupling table before calling this builder. Use
`projected_hf.legacy_check.diagnose_exchange_momentum_orientation` to verify
the choice against the legacy self-energy. See
`references/model-adapters.md` for the explicit common mapping.

## Scalar density convenience API

Use `build_density_density` when there is one density channel and `trans[Q]` is already expanded to the complete microscopic basis:

For Bloch states `sum_G c_k(G) exp(i(k+G).r)` and `trans[Q,j,i] = 1` when
`G_j = G_i + Q`, build the coupling tables with `canonical_coupling_tables`
instead of writing the momentum transfer by hand. It returns
`v_direct[Q] = V(Q)` and `v_exchange[Q,k,p] = V(k-p+Q)`, the orientation paired
with `X[k,p,Q]`:

```python
from projected_hf.interaction import build_density_density, canonical_coupling_tables

v_direct, v_exchange = canonical_coupling_tables(
    kpoints,         # [Nk,d] Cartesian momenta of the psi rows
    q_vectors,       # [Nq,d] Cartesian Q, same order as trans
    lambda q: V(np.linalg.norm(q, axis=-1)),   # bare Fourier V, energy × area
    unit_cell_area=A_uc,  # real-space cell area in matching length units
    q0_value=0.0,    # only if V is singular or q = 0 is excluded by the model
)
kernels = build_density_density(
    psi,             # [Nk,Nmicro,Na]
    trans_full,      # [Nq,Nmicro,Nmicro]
    v_direct,        # [Nq]
    v_exchange,      # [Nq,Nk,Nk]
)
```

For an externally constructed table in this canonical convention, check the
actual entries before building kernels:

```python
from projected_hf.interaction import verify_exchange_orientation

orientation = verify_exchange_orientation(
    v_exchange, kpoints=kpoints, q_vectors=q_vectors,
    interaction=lambda q: V(np.linalg.norm(q, axis=-1)), unit_cell_area=A_uc, q0_value=0.0,
)
kernels = build_density_density(
    psi, trans_full, v_direct, v_exchange,
    metadata={"exchange_orientation": orientation},
)
```

Use the model's actual q=0 prescription in both calls. This check depends on
the declared momenta, units, interaction, and Q ordering being correct; it
supplements independent Wick and legacy comparisons. The general builders
have no geometry arguments and do not silently infer orientation or choose
the table with the larger exchange-energy score.

## Channel-resolved API

Use `build_from_vertices` for layer-resolved, orbital-resolved, or other multichannel interactions:

```python
from projected_hf.interaction import build_from_vertices

kernels = build_from_vertices(
    psi,
    vertices,          # [Nchannel,Nq,Nmicro,Nmicro]
    coupling_direct,   # [Nq,Nchannel,Nchannel]
    coupling_exchange, # [Nq,Nk,Nk,Nchannel,Nchannel]
)
```

`canonical_coupling_tables` also produces these channel tables when the
callable returns `[...,Nchannel,Nchannel]`, for example a layer-resolved
`V_ll'(q)`. A basis written as `exp(i(k-G).r)` or the opposite translation
reverses the transfer; such an adapter derives its own table and validates
it against an independent microscopic or legacy self-energy reference.

For a layer density, a typical vertex is

```text
Gamma[layer,Q] = trans_G[Q] tensor projector_layer tensor identity_sublattice_spin.
```

## Adapter responsibilities

Perform these tasks before calling the builder:

- normalize active columns;
- order microscopic and active indices explicitly;
- expand plane-wave translations to the full microscopic basis;
- evaluate the declared exchange transfer in the momentum orientation paired
  with canonical `X[k,p,Q]`; do not copy a legacy `p-k+Q` table until its
  bra/ket order has been mapped;
- convert layer distances, dielectric constants, areas, and units;
- remove any legacy `Nk` normalization from the interaction arrays;
- decide whether inactive filled bands are represented by `rho_reference` or absorbed into `h0`.

## Required explicit JAX implementation

The complete arrays KH and KF, each with shape
[Nk,Nk,Na,Na,Na,Na], are mandatory outputs. Include all declared Q values in
the sums. The production equations are the canonical equations above with only
the array namespace changed to JAX:

~~~python
@jax.jit
def canonical_hartree(psi, vertices, vd):
    form_direct = jnp.einsum(
        "kma,Aqmn,knb->kqAab", psi.conj(), vertices, psi, optimize=True
    )
    return jnp.einsum(
        "qAB,kqAab,pqBdc->kpabcd",
        vd, form_direct, form_direct.conj(), optimize=True,
    )

@jax.jit
def canonical_fock(psi, vertices, vx):
    form_exchange = jnp.einsum(
        "kma,Aqmn,pnd->kpqAad", psi.conj(), vertices, psi, optimize=True
    )
    return jnp.einsum(
        "qkpAB,kpqAad,kpqBbc->kpabcd",
        vx, form_exchange, form_exchange.conj(), optimize=True,
    )

@jax.jit
def contract_kernel(kernel, rho):
    return jnp.einsum("kpabcd,pdc->kab", kernel, rho, optimize=True)
~~~

Build Hartree and Fock sequentially to reduce construction-time peak memory,
then retain or save both complete kernels. Memory mapping complete arrays,
reloading a previously validated complete kernel, and distributing the
construction of exact output blocks are implementation details that preserve
this contract. Contracting vertices directly with rho, dropping Q terms,
replacing KH/KF by factors, or constructing only the current self-energy does
not preserve it.

The bundled implementation follows the current R5G project backend: JAX JIT,
JAX einsum, and complex64 interaction arrays. NumPy may independently reproduce
the equations on a small test mesh, but it is not the production contraction
backend.
