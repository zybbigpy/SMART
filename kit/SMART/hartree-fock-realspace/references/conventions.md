# Conventions and interaction functional

## Density and basis

The local index i includes site and orbital. Each i has two spin states, in interleaved order `(i up, i down)`. Matrix rows are annihilation indices:

`rho_ab(k) = <c†_b(k)c_a(k)> = sum_n u_an(k) f_n(k) u*_bn(k)`.

Use eigenvectors as columns. The one-body contraction is `Tr(h rho)`, not an elementwise untransposed product. Complex off-diagonal density tests are necessary: real or collinear examples cannot detect every transpose mistake.

For a normalized uniform mesh, write `<A>_k = sum_k A/Nk`. The bundled core uses this average; do not multiply U or V by another `1/Nk`. All initial equations below are per magnetic supercell; divide by its number of primitive cells only for reporting.

## True-position Fourier gauge

Define `c_i(k) = sum_R exp[-i k·(R+tau_i)] c_Ri / sqrt(Nk)`. The coefficient of `c†_0i c_Rj`, which hops from `(R,j)` to `(0,i)`, contributes

`h0_ij(k) = t_ij(R) exp[+i k·(R+tau_j-tau_i)]`.

The code applies no Peierls factor itself. A complex `t_ij(R)` is the
coefficient of `c_i^dagger c_Rj`, describing hopping from `R + tau_j` to
`tau_i`; its reverse amplitude is its complex conjugate. If a vector potential
is present, include the phase in that amplitude as
`t_ij(R) = t0 exp[i (q/hbar) integral_(R+tau_j)^(tau_i) A dot dl]`, with signed
charge `q = -e` for electrons. The Bloch phase above is multiplied separately.

Using only `exp(+i k dot R)` for `h0` while supplying true orbital positions
leaves the hopping and bond-exchange gauges inconsistent. Either use the
declared true-position gauge throughout or transform the Hamiltonian,
densities, and vertices together. The existing template smoke test compares
the periodic chain with an independently unfolded finite ring.

The real-space spin block is

`D_ij(R) = <c†_Rj c_0i> = <exp[-i k·(R+tau_j-tau_i)] rho_ij(k)>_k`.

In particular `D_i = <rho_ii(k)>_k`, `n_i = Tr D_i`, `S_i = (1/2) Tr(D_i sigma)`, and `D_i = n_i I/2 + S_i·sigma`. The vector formula includes the imaginary off-diagonal entries and hence S_y. The reverse block satisfies `D_ji(-R)=D_ij(R)†`.

Translations passed to the core are Cartesian supercell translations, in the same units as positions and reciprocal k coordinates; convert integer cell offsets using the cell vectors in the adapter. A cell-periodic Bloch convention is also mathematically possible, but requires transforming h, rho, and every bond phase together. Do not remove intracell phases only from the Fock term.

## Pair enumeration

U is a scalar or one real value per site. An interaction entry `(i,j,R,V)` denotes the physical pair `(0,i),(R,j)` and all its supercell translations. Supply one representative of `(i,j,R)` and `(j,i,-R)`, not both. V is real and pair symmetric. The excluded self-interaction is only `(i=i,R=0)`; `(i=i,R!=0)` is an ordinary intercell pair. Negative V is mathematically allowed. Do not silently truncate range or replace periodic images by a minimum-image prescription.

Let B contain these once-counted pair orbits. The direct Wick energy is

`E[rho] = <Tr(h0 rho)>_k + E_U + E_V`,

`E_U = sum_i U_i/2 [(Tr D_i)^2 - Tr(D_i^2)]`

`    = sum_i U_i [n_i^2/4 - |S_i|^2]`,

`E_V = sum_(i,j,R) in B V_ij(R) [n_i n_j - Tr(D_ij(R) D_ij(R)†)]`.

This expression is for a normal, number-conserving Gaussian state; superconducting anomalous contractions are not included. A general multiorbital Coulomb tensor with Hund/pair-hopping terms is not represented by density-density V and must not be relabeled as such.

## Mean-field derivative

The onsite block receives `U_i(n_i I-D_i)`. For each entry in B, add `V n_j I` at i and `V n_i I` at j. If i=j but R!=0, both endpoint contributions belong to that site's block.

For that same entry, add the exchange block

`Sigma_ij(k) += -V D_ij(R) exp[+i k·(R+tau_j-tau_i)]`

and its Hermitian reverse. Include every spin matrix element, even for spin-independent hopping and interactions. The functional derivative must satisfy

`delta E = <Tr[(h0+Sigma[rho]) delta rho]>_k`.

Verify it numerically for random complex Hermitian densities and perturbations, including intercell V. Checking only Hermiticity cannot catch a wrong Fock Fourier phase or a factor of two.

## Energy consistency and physical output

For this purely quadratic interaction functional, `E_int[rho] = (1/2)<Tr(Sigma[rho] rho)>_k`. Thus

`E = <Tr((h0+Sigma[rho])rho)>_k - E_int[rho]`.

This becomes `sum f eps/Nk - E_int[rho]` only when those eigenvalues diagonalize `h0+Sigma[rho]` and the same rho is built from them. Away from self-consistency, save the actual generating Hamiltonian and evaluate the direct Wick energy instead of mixing input-field band sums and output-field corrections. Keep algebraic energy identities separate from the mismatch between the generating Hamiltonian and the updated Hamiltonian.

At fixed N and nonzero temperature rank the Helmholtz free energy `F=E-T S`, with `S=-k_B <sum_n[f ln f+(1-f)ln(1-f)]>_k`. At fixed chemical potential use the grand potential. Record whether temperature input denotes T or the energy k_B T.

The bundled fixed-N core takes `SCFSettings.temperature = k_B T` in Hamiltonian
energy units. Its returned `energies["entropy"]` is the dimensionless `S/k_B`,
so `free_energy = total - temperature * entropy`. For the shared legacy eV
convention, convert kelvin using `temperature = 0.0259 * T_K / 300`.
Grand-canonical filling is not implemented by the bundled runner.

Validate the saved chemical potential against the occupations. At finite
temperature it must reproduce the Fermi-Dirac distribution; at zero temperature
any value in the filling gap is valid, and fractional shells use the declared
degeneracy tolerance. A chemical potential outside that interval cannot be
accepted merely because the saved occupations have the right total charge.
