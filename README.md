# Ill-Conditioned Inverse Systems: Stability, Semi-Convergence, and Tikhonov Regularization

Independent computational study analyzing noise amplification, observed Gauss–Seidel semi-convergence, and SVD-based Tikhonov regularization for a 1D Fredholm integral equation of the first kind discretized with a normalized Gaussian kernel on $[0, 1]$ ($n = 80$, $\sigma = 0.0200$).

> **Scope note:** This is a synthetic 1D Gaussian deblurring prototype with finite-interval truncation (zero-extension boundary model, not periodic convolution and not a CT/MRI forward model). Synthetic data use the same discrete matrix $A$ for blurring and inversion to isolate ill-conditioning from discretization mismatch.

## Verified Results (`float64`, seed `42`)

- **Matrix & normalization:** $n = 80$, $h = 0.01250$, kernel prefactor $1/(\sqrt{2\pi}\,\sigma) = 19.947114$, $\max\vert{}A - A^T\vert{} = 0.00 \times 10^0$
- **Spectrum (SVD vs. `eigvalsh`):** $\sigma_1 = 9.981218 \times 10^{-1}$, $\sigma_{80} = \lambda_{\min} = 6.875890 \times 10^{-6}$, $\max\vert{}\sigma_i - \lambda_i\vert{} = 9.992 \times 10^{-16}$
- **Condition number:** $\kappa_2(A) = \sigma_1 / \sigma_{80} = 1.4516 \times 10^5$ (warning indicator $\kappa_2(A)\epsilon_{\mathrm{mach}} = 3.223 \times 10^{-11}$, far below $10^{-3}$; heuristic check rather than a formal error guarantee)
- **Normalized noise:** $\delta = \Vert{}\eta\Vert{}_2 / \Vert{}b_{\mathrm{true}}\Vert{}_2 = 0.010000$ ($1.00\%$; $\Vert{}\eta\Vert{}_2 = 4.165638 \times 10^{-2}$). The noisy-data ratio $\Vert{}\eta\Vert{}_2 / \Vert{}b^\delta\Vert{}_2 = 0.9998\%$ is plotted separately as the residual-history floor.

| Method / Rule | Parameter | Relative $L_2$ Error | $\Vert{}Ax - b^\delta\Vert{}_2 / \Vert{}\eta\Vert{}_2$ | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Theoretical bound ($\kappa_2(A)\delta$) | — | $1.4516 \times 10^5\%$ | — | Upper bound |
| Naive direct solve ($A^{-1}b^\delta$) | — | $3.6872 \times 10^4\%$ | — | `err/bound = 0.2540` (satisfied) |
| Gauss–Seidel (oracle best) | $k^* = 4$ | $24.20\%$ | — | Rel. res. $13.347\%$; uses $x_{\mathrm{true}}$ |
| Gauss–Seidel (final iterate) | $k = 2000$ | $5217.05\%$ | — | Rel. res. $0.298\%$; $\rho(G_{\mathrm{GS}}) \approx 0.999945$ |
| Tikhonov — L-curve corner | $\alpha_L = 3.793 \times 10^{-5}$ | $28.34\%$ | $0.5524$ | Grid idx `216`; under-regularized in this run |
| Tikhonov — Morozov ($\tau = 1.0$) | $\alpha_M = 5.680 \times 10^{-3}$ | $12.24\%$ | $1.0145$ | Grid idx `278`; $\kappa_{\mathrm{reg}}(\alpha_M) = 1.764 \times 10^2$ |
| Tikhonov — Oracle optimum | $\alpha^* = 2.154 \times 10^{-3}$ | $11.88\%$ | — | Grid idx `266`; uses $x_{\mathrm{true}}$ |

In this run, Morozov's rule uses the known synthetic $\Vert{}\eta\Vert{}_2$ (real problems require estimating the noise norm), searches $\alpha \in [10^{-12}, 10^2]$ over 400 log-spaced points, and reduces the normal-equation condition number to $\kappa_{\mathrm{reg}}(\alpha_M) = 1.764 \times 10^2$ (matching the bound $(\sigma_1^2 + \alpha_M)/\alpha_M = 1.764 \times 10^2$). Gauss–Seidel exhibits observed semi-convergence with $\kappa_2(D+L) = 5.005$ and $\rho(G_{\mathrm{GS}}) \approx 0.999945 < 1$.

## Repository Structure

```text
ill-conditioned-inverse-systems/
├── src/
│   └── project1_tikhonov_gs.py
├── figures/
│   ├── fig1_spectrum_and_conditioning.png
│   ├── fig2_gs_semiconvergence.png
│   └── fig3_tikhonov_reconstruction.png
├── report/
│   └── project1_report.pdf
└── README.md
```

## How to Run

```bash
pip install numpy matplotlib
python src/project1_tikhonov_gs.py
```

Running the script reproduces the console audit summary and saves all three high-resolution figures into `figures/`.

## Report

The full technical report is available in [`report/project1_report.pdf`](report/project1_report.pdf).