# Subspace-Projected Schrödinger–van Trees Lower Bounds for Singular Statistical Models

**Author:** Josh Roberts  
**Repository:** `https://github.com/jrobert1430-cyber/schrodinger-vantrees-polarity`

Analytic proofs, reproducible symbolic/numerical verification suite, and standalone arXiv-ready LaTeX manuscript ([`paper/main.pdf`](paper/main.pdf)) for:

> **Subspace-Projected Schrödinger–van Trees Lower Bounds for Singular Statistical Models: Virial Equipartition, Half-Line Shifts, and Finite-Box Boundary Pressure**

## Summary of Results

Building on Tsang's Schrödinger-operator formulation of the van Trees / Gill–Levit inequality (Phys. Rev. A 102, 062217, 2020) and classical quantum virial and Hadamard scaling identities:

1. **Subspace-Projected Schrödinger–van Trees Bound (Theorem 2.1):**
   For any Fisher-regular statistical model on open $\Omega \subseteq \mathbb{R}^d$ and any $k$-dimensional singular subspace $S$ with orthonormal basis $U$ and $\operatorname{tr} I_S \in L^1_{\mathrm{loc}}(\Omega_S)$,
   $$\inf_T \sup_{\theta \in \Omega} \mathbb{E}_\theta\bigl[\|P_S(T(Y)-\theta)\|_2^2\bigr] \ge \frac{k^2}{E_0(H_S)}, \qquad H_S := -4\Delta_S + \operatorname{tr}(U^T I(\theta) U),$$
   eliminating regular-coordinate trace contamination in anisotropic models.
2. **Dimension-Independent Virial Equipartition, Finite-$n$ Lower Bounds & Matching Plug-In Rate (Theorem 3.1, Proposition 3.2):**
   For identifiable $d$-dimensional isotropic $p$-th order singular models on $\mathbb{R}^d$ with $\operatorname{tr} I_n(\theta) = n c \|\theta\|_2^{2p}$ ($p > 0$):
   - $\operatorname{tr} I(\pi_n^*) / \mathbb{E}_{\pi_n^*}[\operatorname{tr} I_n(\theta)] = p$ for the van Trees-optimal prior $\pi_n^* = \phi_0^2$, independent of $n, c, d$.
   - $R_{\text{minimax}}(n) \ge d^2 (n c)^{-1/(p+1)} / E_0(-4\Delta_u + \|u\|^{2p})$, with closed forms at $p = 1/2$ (Airy zeros) and $p = 1$ ($E_0 = 2d$), matched in rate by the inverse-mean plug-in estimator on the Gaussian shift-power family.
   - Deterministic quadrature confirms the exact $n$-invariant Bayes-MSE-to-van-Trees ratios $1.2511$ ($p=1$), $1.3270$ ($p=2$), and $1.3332$ ($p=3$).
3. **Finite-Box Virial Boundary-Pressure Identity & Half-Line Odd Shift (Theorem 4.1):**
   On $[-L, L]$ with Dirichlet BCs, $T - p V = 4 L (\phi_0'(L))^2 > 0$; on $(0, \infty)$, $\phi(0) = 0$ shifts the bound to the odd first-excited state ($3\times$ weakening of the van Trees constant at $p=1$; $3.583\times$ at $p=2$).
4. **Five Verified Boundary Obstructions:** half-line shift, $d=2$ anisotropic trace collapse ($9.36\times$ sharper at $n=1000$), bounded-domain virial pressure, non-Fisher-regular $\mathrm{Uniform}[0, \theta]$ ($O(n^{-2})$), and non-confining $I(\theta) = (1+\theta^2)^{-1}$ (certifying infinite minimax risk on $\mathbb{R}$, with finite-box floors growing as $1/E_0(L)$).

## Reproducibility

```bash
# Requires Python 3.10+, numpy, sympy
python3 verify/verify_schrodinger_vantrees.py --read-only
```

Omit `--read-only` to regenerate `verify/verification_receipt.json`.

## License & Citation

Dual-licensed under `Apache-2.0` (code) and `CC-BY-4.0` (manuscript prose); see `LICENSE` and `CITATION.cff`.

## AI-Assistance and Reproducible Verification Disclosure

Portions of the symbolic exploration, numerical verification scripting, and manuscript preparation were assisted by custom locally trained reasoning models and an automated verification harness developed by the author, alongside general-purpose large language model assistants (Gemini and Claude). All proofs are self-contained and every symbolic identity, spectroscopic constant, and deterministic quadrature comparison is independently reproduced by `verify/verify_schrodinger_vantrees.py`; none of these models or tools are required to verify any result in the paper.
