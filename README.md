# Subspace-Projected Schrödinger–van Trees Lower Bounds for Singular Statistical Models

[![Live Pages Site](https://img.shields.io/badge/GitHub%20Pages-Live%20Report-38bdf8?style=flat-square)](https://jrobert1430-cyber.github.io/schrodinger-vantrees-polarity/)
[![Manuscript PDF](https://img.shields.io/badge/Paper-main.pdf-a78bfa?style=flat-square)](paper/main.pdf)
[![Verification Suite](https://img.shields.io/badge/Verify-PASS-4ade80?style=flat-square)](verify/verify_schrodinger_vantrees.py)

**Author:** Josh Roberts  
**Repository:** `https://github.com/jrobert1430-cyber/schrodinger-vantrees-polarity`

> [!IMPORTANT]
> **Plain-English Bottom Line:** Standard Cramér–Rao / van Trees lower bounds collapse to a vacuous $O(n^{-1})$ rate whenever even one non-singular coordinate contaminates the Fisher trace, and break down silently on bounded domains or half-lines. By slicing onto a $k$-dimensional singular subspace $S$ and mapping the van Trees prior optimization to a Dirichlet Schrödinger ground-state problem $H_S = -4\Delta_S + \operatorname{tr}(U^T I(\theta) U)$, we obtain exact finite-sample $n^{-1/(p+1)}$ minimax constants, a universal dimension-independent virial equipartition law $T/V = p$, a $9.36\times$ sharper bound at $n=1000$ in anisotropic models, and exact Dirichlet boundary shifts ($3\times$ at $p=1$, $3.583\times$ at $p=2$)—all analytically proved in [`paper/main.pdf`](paper/main.pdf) and independently checked by [`verify/verify_schrodinger_vantrees.py`](verify/verify_schrodinger_vantrees.py).

![Quantitative Overview of Schrödinger–van Trees Singular Spectroscopy](figures/overview.svg)

Analytic proofs, reproducible symbolic/numerical verification suite, and standalone arXiv-ready LaTeX manuscript ([`paper/main.pdf`](paper/main.pdf)) for:

> **Subspace-Projected Schrödinger–van Trees Lower Bounds for Singular Statistical Models: Virial Equipartition, Half-Line Shifts, and Finite-Box Boundary Pressure**

## Summary of Results

Building on Tsang's Schrödinger-operator formulation of the van Trees / Gill–Levit inequality (Phys. Rev. A 102, 062217, 2020) and classical quantum virial and Hadamard scaling identities:

1. **Subspace-Projected Schrödinger–van Trees Bound (Theorem 2.1):**
   For any Fisher-regular statistical model on open $\Omega \subseteq \mathbb{R}^d$ and any $k$-dimensional singular subspace $S$ with orthonormal basis $U$ and $\operatorname{tr} I_S \in L^1_{\mathrm{loc}}(\Omega_S)$,

   $$\inf_T \sup_{\theta \in \Omega} \mathbb{E}_\theta\bigl[\|P_S(T(Y)-\theta)\|_2^2\bigr] \ge \frac{k^2}{E_0(H_S)}, \qquad H_S := -4\Delta_S + \operatorname{tr}(U^T I(\theta) U),$$

   eliminating regular-coordinate trace contamination in anisotropic models.

2. **Dimension-Independent Virial Equipartition, Finite-Sample Lower Bounds & Matching Plug-In Rate (Theorem 3.1, Proposition 3.2):**
   For identifiable $d$-dimensional isotropic $p$-th order singular models on $\mathbb{R}^d$ with $\operatorname{tr} I_n(\theta) = n c \|\theta\|_2^{2p}$ ($p > 0$):
   - $\operatorname{tr} I(\pi_n^*) / \mathbb{E}_{\pi_n^*}[\operatorname{tr} I_n(\theta)] = p$ for the van Trees-optimal prior $\pi_n^* = \phi_0^2$, independent of $n, c, d$.
   - $R_{\text{minimax}}(n) \ge d^2 (n c)^{-1/(p+1)} / E_0(-4\Delta_u + \|u\|^{2p})$, with closed forms at $p = 1/2$ (Airy zeros: $E_0 = 4^{1/3}|a_1'| = 1.617233$) and $p = 1$ ($E_0 = 2d$, yielding $R_{\text{minimax}}(n) \ge \frac{d}{2}(nc)^{-1/2}$), matched in rate by the inverse-mean plug-in estimator $\hat{\theta}_n = \mu^{-1}(\bar{Y}_n)$ on the Gaussian shift-power family $Y_i \sim \mathcal{N}(\theta|\theta|^p/(p+1), \sigma^2)$.
   - Deterministic quadrature confirms the exact $n$-invariant Bayes-MSE-to-van-Trees ratios $1.2511$ ($p=1$), $1.3270$ ($p=2$), and $1.3332$ ($p=3$) (e.g., at $p=2, n=10^4$: exact Bayes MSE $0.02305$ vs. van Trees floor $0.01737$).

3. **Finite-Box Virial Boundary-Pressure Identity & Half-Line Odd Shift (Theorem 4.1):**
   On $[-L, L]$ with Dirichlet BCs $\phi(\pm L) = 0$, $T - p V = 4 L (\phi_0'(L))^2 > 0$ (equivalently $-(L/2)\, dE_0/dL$ via Hadamard/Hellmann–Feynman domain differentiation). On $(0, \infty)$, $\phi(0) = 0$ shifts the bound to the odd first-excited state ($3\times$ weakening of the van Trees constant at $p=1$; $3.583\times$ at $p=2$; $3.880\times$ at $p=4$). In $d=3$, the $s$-wave radial ground state maps identically onto the 1D odd first-excited state ($E_0(\mathcal{H}_{3,p}) = E_1^{\mathrm{odd}}(\mathcal{H}_{1,p})$).

4. **Five Verified Boundary Obstructions (Section 5):**
   - **CX1 (Identifiability & Half-Line Shift):** $\mathcal{N}(\theta^2/2, \sigma^2)$ is unidentifiable on $\mathbb{R}$; restricting to $(0, \infty)$ forces $\phi(0)=0$ and weakens the van Trees lower-bound constant by $3.000\times$ ($p=1$) and $3.583\times$ ($p=2$).
   - **CX2 (Anisotropic Trace Collapse):** For $I_n = \mathrm{diag}(n\theta_1^4, n)$ at $n=1000$, naive full-space trace van Trees yields $\le 4/n = 0.0040$, whereas 1D singular-subspace projection recovers $0.03743$ ($9.36\times$ sharper, scaling $n^{2/3}$ faster).
   - **CX3 (Bounded-Domain Virial Breakdown):** On $[-1, 1]$, $T/V = 75.863 \gg 1$ ($p=1$) and $241.038 \gg 2$ ($p=2$), matching $T - pV = 4L(\phi_0'(L))^2$ to $\le 1.04 \times 10^{-5}$ relative error.
   - **CX4 (Fisher-Regularity Violation):** $\mathrm{Uniform}[0, \theta]$ has parameter-dependent support; the MLE attains $\mathbb{E}[(T-\theta)^2]/\theta^2 = 2/((n+1)(n+2)) = 1.941 \times 10^{-4}$ at $n=100$ (rate $O(n^{-2})$), bypassing van Trees integration by parts.
   - **CX5 (Non-Confining Decaying Fisher Potential):** For $I(\theta) = (1 + \theta^2)^{-1}$, the essential spectrum reaches $0$, certifying infinite minimax risk on $\mathbb{R}$ ($E_0 \to 0$ as $L \to \infty$, dropping from $0.3052$ at $L=10$ to $0.004627$ at $L=100$).

## Multi-$p$ Spectroscopy & Quadrature Summary

| $p$ | Rate | $E_0(\mathcal{H}_{1,p})$ | $E_1^{\mathrm{odd}}(\mathcal{H}_{1,p})$ | Penalty $E_1^{\mathrm{odd}}/E_0$ | Virial $T/V$ | Bayes / VT Ratio |
|---:|:---:|---:|---:|---:|---:|---:|
| 0.5 | $n^{-2/3}$ | 1.617233 | 3.711514 | 2.2950× | 0.500083 | — |
| 1.0 | $n^{-1/2}$ | 2.000000 | 6.000000 | 3.0000× | 1.000032 | 1.2511× |
| 1.5 | $n^{-2/5}$ | 2.350117 | 7.927311 | 3.3732× | 1.500039 | — |
| 2.0 | $n^{-1/3}$ | 2.671945 | 9.574576 | 3.5834× | 2.000040 | 1.3270× |
| 3.0 | $n^{-1/4}$ | 3.237990 | 12.271410 | 3.7898× | 3.000049 | 1.3332× |
| 4.0 | $n^{-1/5}$ | 3.715992 | 14.417115 | 3.8797× | 4.000063 | — |

## Repository Structure

| File | Description |
|---|---|
| [`paper/main.tex`](paper/main.tex) | Standalone arXiv-ready LaTeX manuscript (259 lines, 3 theorems, 1 proposition) |
| [`paper/main.pdf`](paper/main.pdf) | Compiled PDF manuscript |
| [`paper/references.bib`](paper/references.bib) | BibTeX bibliography |
| [`verify/verify_schrodinger_vantrees.py`](verify/verify_schrodinger_vantrees.py) | Standalone SymPy + finite-difference spectroscopy & quadrature verifier |
| [`verify/verification_receipt.json`](verify/verification_receipt.json) | Exact JSON receipt from the verification suite |
| [`figures/overview.svg`](figures/overview.svg) | Quantitative overview SVG figure |
| [`docs/index.html`](docs/index.html) | GitHub Pages interactive report |

## Assumptions, Verification & How to Challenge / Reproduce

- **Core Assumptions:**
  1. $L^2$-differentiability (Fisher regularity) on an open parameter set $\Omega \subseteq \mathbb{R}^d$ with $\operatorname{tr} I_S \in L^1_{\mathrm{loc}}(\Omega_S)$ on the projected slice (violated by parameter-dependent support models such as $\mathrm{Uniform}[0, \theta]$, Obstruction CX4).
  2. Global identifiability on $\Omega$ when transferring lower bounds to an identifiable estimation problem (e.g., $\mathcal{N}(\theta|\theta|^p/(p+1), \sigma^2)$ on $\mathbb{R}$ vs. unidentifiable $\mathcal{N}(\theta^2/2, \sigma^2)$ restricted to $(0, \infty)$, Obstruction CX1).
  3. Dirichlet boundary conditions $\phi|_{\partial\Omega} = 0$ required for the van Trees integration-by-parts identity.
- **How to Reproduce Locally:**
  ```bash
  # Requires Python 3.10+, numpy, sympy (or via uv):
  python3 verify/verify_schrodinger_vantrees.py --read-only
  # Or using uv without modifying your system Python environment:
  uv run --with numpy --with sympy python3 verify/verify_schrodinger_vantrees.py --read-only
  ```
  Omit `--read-only` to regenerate [`verify/verification_receipt.json`](verify/verification_receipt.json). To recompile the manuscript PDF:
  ```bash
  cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```
- **How to Challenge / Falsify:**
  1. Check the SymPy closed forms (`E_0 = 2*d*sqrt(alpha)`, half-line `6*sqrt(alpha)`, general dilation virial `T_0 / V_0 = p`) directly in lines 153–190 of [`verify/verify_schrodinger_vantrees.py`](verify/verify_schrodinger_vantrees.py).
  2. Independently solve $H_{1,p} = -4\, d^2/du^2 + |u|^{2p}$ with a spectral Chebyshev or shooting solver and compare against the Richardson-extrapolated values (`M=399` vs `M=799`) and exact Airy/harmonic/quartic references in `verify/verification_receipt.json`.
  3. Any Fisher-regular identifiable model violating Theorem 2.1's floor or Theorem 4.1's boundary-pressure identity $T - pV = 4L(\phi_0'(L))^2$ would refute the claims.

## License & Citation

Dual-licensed under `Apache-2.0` (code) and `CC-BY-4.0` (manuscript prose); see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).

## AI-Assistance and Reproducible Verification Disclosure

Portions of the symbolic exploration, numerical verification scripting, and manuscript preparation were assisted by custom locally trained reasoning models and an automated verification harness developed by the author, alongside general-purpose large language model assistants (Gemini and Claude). All proofs are self-contained and every symbolic identity, spectroscopic constant, and deterministic quadrature comparison is independently reproduced by `verify/verify_schrodinger_vantrees.py`; none of these models or tools are required to verify any result in the paper.
