import os
import numpy as np
import matplotlib.pyplot as plt


def build_gaussian_matrix(n: int, sigma: float):
    """
    Midpoint-rule discretization of the 1D Fredholm integral equation on [0, 1]
    (zero-extension / truncated kernel near the endpoints):
        int_0^1 K(s, t) x(t) dt = b(s)
    with normalized Gaussian kernel:
        K(s, t) = (1 / (sqrt(2 * pi) * sigma)) * exp(-(s - t)^2 / (2 * sigma^2)).
    """
    h = 1.0 / n
    t = (np.arange(n) + 0.5) * h
    diff = t[:, None] - t[None, :]
    prefactor = 1.0 / (np.sqrt(2.0 * np.pi) * sigma)
    A = h * prefactor * np.exp(-0.5 * (diff / sigma) ** 2)
    return A, t, h


def rel_l2_pct(x_hat: np.ndarray, x_true: np.ndarray) -> float:
    return 100.0 * np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true)


def gauss_seidel_solve(A: np.ndarray, b: np.ndarray, x_true: np.ndarray, max_iter: int = 2000):
    """From-scratch Gauss-Seidel iteration tracking relative error and residual."""
    n = len(b)
    x = np.zeros(n, dtype=np.float64)
    b_norm = np.linalg.norm(b)
    err_hist = np.zeros(max_iter, dtype=np.float64)
    res_hist = np.zeros(max_iter, dtype=np.float64)

    best_err = np.inf
    k_opt = 1
    x_best = x.copy()

    for k in range(max_iter):
        for i in range(n):
            left = np.dot(A[i, :i], x[:i])
            right = np.dot(A[i, i + 1 :], x[i + 1 :])
            x[i] = (b[i] - left - right) / A[i, i]
        err_k = rel_l2_pct(x, x_true)
        err_hist[k] = err_k
        res_hist[k] = 100.0 * np.linalg.norm(A @ x - b) / b_norm
        if err_k < best_err:
            best_err = err_k
            k_opt = k + 1
            x_best = x.copy()

    return err_hist, res_hist, k_opt, x_best


def main():
    os.makedirs("figures", exist_ok=True)
    rng = np.random.default_rng(42)

    # Discretization chosen so A is strongly ill-conditioned yet resolved in float64
    n = 80
    sigma = 0.020
    delta_target = 0.01  # 1% relative L2 noise norm: ||eta||_2 / ||b_true||_2 = 0.01
    eps = np.finfo(np.float64).eps

    A, t, h = build_gaussian_matrix(n, sigma)

    # Composite test signal: smooth Gaussian bump + discontinuous rectangular step
    x_true = (
        np.exp(-((t - 0.30) ** 2) / (2.0 * 0.045**2))
        + np.where((t >= 0.58) & (t <= 0.78), 0.9, 0.0)
    )
    b_true = A @ x_true

    # Explicitly norm-normalized synthetic Gaussian noise
    raw_noise = rng.standard_normal(n)
    eta = delta_target * np.linalg.norm(b_true) * (raw_noise / np.linalg.norm(raw_noise))
    eta_norm = np.linalg.norm(eta)
    b_noisy = b_true + eta
    delta_actual = eta_norm / np.linalg.norm(b_true)
    delta_noisy_pct = 100.0 * eta_norm / np.linalg.norm(b_noisy)

    # Spectral audit: SVD vs symmetric eigendecomposition
    U, s, Vt = np.linalg.svd(A)
    evals = np.linalg.eigvalsh(A)[::-1]
    sym_err = float(np.max(np.abs(A - A.T)))
    min_eval = float(evals[-1])
    svd_eig_max_diff = float(np.max(np.abs(s - evals)))
    kappa_svd = float(s[0] / s[-1])
    kappa_eps_prod = kappa_svd * eps

    # Direct (naive) unregularized inversion & perturbation bound check
    x_naive = np.linalg.solve(A, b_noisy)
    err_naive_ratio = float(np.linalg.norm(x_naive - x_true) / np.linalg.norm(x_true))
    err_naive_pct = 100.0 * err_naive_ratio
    bound_ratio = kappa_svd * delta_actual
    bound_pct = 100.0 * bound_ratio
    bound_holds = err_naive_ratio <= bound_ratio

    # Explicit Gauss-Seidel iteration matrix G_GS = -(D + L)^(-1) U
    D_mat = np.diag(np.diag(A))
    L_mat = np.tril(A, -1)
    U_mat = np.triu(A, 1)
    DL_mat = D_mat + L_mat
    cond_DL = float(np.linalg.cond(DL_mat))
    G_gs = np.linalg.solve(DL_mat, -U_mat)
    rho_gs = float(np.max(np.abs(np.linalg.eigvals(G_gs))))

    max_iter = 2000
    gs_errs, gs_res, k_opt, x_gs_opt = gauss_seidel_solve(
        A, b_noisy, x_true, max_iter=max_iter
    )

    # Tikhonov regularization via SVD filter factors (avoids squaring kappa_2(A))
    alphas = np.logspace(-12, 2, 400)  # [10^-12, 10^2]
    Utb_true = U.T @ b_true
    Utb_noisy = U.T @ b_noisy

    tik_sols = np.zeros((len(alphas), n), dtype=np.float64)
    tik_errs = np.zeros(len(alphas), dtype=np.float64)
    res_norms = np.zeros(len(alphas), dtype=np.float64)
    sol_norms = np.zeros(len(alphas), dtype=np.float64)

    for idx, a in enumerate(alphas):
        coeff = (s / (s**2 + a)) * Utb_noisy
        x_a = Vt.T @ coeff
        tik_sols[idx] = x_a
        tik_errs[idx] = rel_l2_pct(x_a, x_true)
        res_norms[idx] = np.linalg.norm(A @ x_a - b_noisy)
        sol_norms[idx] = np.linalg.norm(x_a)

    # Morozov discrepancy principle (tau = 1.0 using known synthetic ||eta||_2)
    idx_mor = int(np.argmin(np.abs(res_norms - eta_norm)))
    alpha_mor = float(alphas[idx_mor])
    x_mor = tik_sols[idx_mor]
    err_mor = float(tik_errs[idx_mor])
    res_mor = float(res_norms[idx_mor])
    kappa_reg_mor_actual = float((s[0] ** 2 + alpha_mor) / (s[-1] ** 2 + alpha_mor))
    kappa_reg_mor_bound = float((s[0] ** 2 + alpha_mor) / alpha_mor)

    # L-curve corner via maximum positive signed curvature on (log ||Ax-b||, log ||x||)
    log_a = np.log(alphas)
    log_r = np.log(np.maximum(res_norms, 1e-300))
    log_x = np.log(np.maximum(sol_norms, 1e-300))
    dx = np.gradient(log_r, log_a)
    dy = np.gradient(log_x, log_a)
    d2x = np.gradient(dx, log_a)
    d2y = np.gradient(dy, log_a)
    curvature = (dx * d2y - dy * d2x) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-30)

    interior = np.arange(5, len(alphas) - 5)
    idx_lc = int(interior[np.argmax(curvature[interior])])
    alpha_lc = float(alphas[idx_lc])
    x_lc = tik_sols[idx_lc]
    err_lc = float(tik_errs[idx_lc])
    res_lc = float(res_norms[idx_lc])

    # Oracle optimal alpha (benchmark only; not available without x_true)
    idx_opt = int(np.argmin(tik_errs))
    alpha_opt = float(alphas[idx_opt])
    err_opt = float(tik_errs[idx_opt])

    # --- PRINT FULL AUDIT SUMMARY ---
    print("=== PROJECT 1 AUDITED RESULTS (DOUBLE-PRECISION CHECK) ===")
    print(f"Grid n={n}, h={h:.5f}, Gaussian sigma={sigma:.4f}, sigma/h={sigma/h:.2f}")
    print(f"Kernel prefactor 1/(sqrt(2*pi)*sigma) = {1.0/(np.sqrt(2.0*np.pi)*sigma):.6f}")
    print(f"Symmetry max|A - A^T|                 = {sym_err:.2e}")
    print(f"Machine epsilon eps_mach              = {eps:.3e}")
    print(f"sigma_1 = {s[0]:.6e}, sigma_n = {s[-1]:.6e}, min_eig = {min_eval:.6e}")
    print(f"max|sigma_i - lambda_i|               = {svd_eig_max_diff:.3e}")
    print(f"kappa_2(A) = sigma_1/sigma_n          = {kappa_svd:.4e}")
    print(f"Warning indicator kappa_2(A)*eps      = {kappa_eps_prod:.3e}  (< 1e-3 rough guide)")
    print(f"Noise ratio ||eta||/||b_true||        = {delta_actual:.6f} (||eta||_2 = {eta_norm:.6e})")
    print(f"Noisy-data ratio ||eta||/||b_noisy||  = {delta_noisy_pct:.4f}%")
    print("-" * 62)
    print(f"Naive direct solve rel L2 error       = {err_naive_pct:.4e}% (ratio {err_naive_ratio:.4e})")
    print(f"Perturbation bound kappa_2(A)*delta   = {bound_pct:.4e}% (ratio {bound_ratio:.4e})")
    print(f"Bound satisfied (err <= kappa*delta)? = {bound_holds} (err/bound = {err_naive_ratio/bound_ratio:.4f})")
    print("-" * 62)
    print(f"Gauss-Seidel spectral radius rho(G)   = {rho_gs:.8f} (< 1 => convergent to x_naive)")
    print(f"cond_2(D + L)                         = {cond_DL:.3e}")
    print(f"GS oracle best k* = {k_opt} / {max_iter} | Rel L2 = {gs_errs[k_opt - 1]:.2f}% | Rel Res = {gs_res[k_opt - 1]:.3f}%")
    print(f"GS final (k={max_iter})          | Rel L2 = {gs_errs[-1]:.2f}% | Rel Res = {gs_res[-1]:.3f}%")
    print("-" * 62)
    print(f"Tikhonov alpha search interval        = [1e-12, 1e+02] ({len(alphas)} log-spaced pts, idx 0..{len(alphas)-1})")
    print(f"Morozov (tau=1.0) : alpha={alpha_mor:.3e} | idx={idx_mor} | Rel L2={err_mor:.2f}% | res/||eta||={res_mor/eta_norm:.4f}")
    print(f"  kappa_2(A^T A + a_M I) actual={kappa_reg_mor_actual:.3e} | bound={kappa_reg_mor_bound:.3e}")
    print(f"L-curve corner    : alpha={alpha_lc:.3e} | idx={idx_lc} | Rel L2={err_lc:.2f}% | res/||eta||={res_lc/eta_norm:.4f}")
    print(f"Oracle optimum    : alpha={alpha_opt:.3e} | idx={idx_opt} | Rel L2={err_opt:.2f}%")

    # --- FIGURE 1: Spectrum & Discrete Picard Condition ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    idx_modes = np.arange(1, n + 1)
    axes[0].semilogy(idx_modes, s, "b-", lw=1.8, label="Singular values $\\sigma_i$ (SVD)")
    axes[0].semilogy(idx_modes[::4], np.maximum(evals[::4], 1e-300), "ro", ms=3.5, label="Eigenvalues $\\lambda_i$ (eigvalsh)")
    axes[0].axhline(s[0] * eps, color="k", ls="--", lw=1.2, label="$\\sigma_1 \\epsilon_{\\mathrm{mach}}$ floor")
    axes[0].set_title(f"Spectrum of $A$ ($\\kappa_2(A) = {kappa_svd:.2e}$)")
    axes[0].set_xlabel("Mode Index $i$")
    axes[0].set_ylabel("Magnitude (log scale)")
    axes[0].legend(fontsize=8.3)
    axes[0].grid(True, which="both", ls="--", alpha=0.4)

    axes[1].semilogy(idx_modes, np.abs(Utb_true), "k-", lw=1.5, label="$|u_i^T b_{\\mathrm{true}}|$")
    axes[1].semilogy(idx_modes, np.abs(Utb_noisy), "c.", ms=4.0, label="$|u_i^T b^\\delta|$")
    axes[1].semilogy(idx_modes, np.abs(Utb_noisy) / s, "r--", lw=1.3, label="Picard ratio $|u_i^T b^\\delta|/\\sigma_i$")
    axes[1].set_title("Discrete Picard Plot (Small-$\\sigma_i$ Amplification)")
    axes[1].set_xlabel("Mode Index $i$")
    axes[1].set_ylabel("Coefficient Magnitude (log scale)")
    axes[1].legend(fontsize=8.3)
    axes[1].grid(True, which="both", ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("figures/fig1_spectrum_and_conditioning.png", dpi=300)
    plt.close()

    # --- FIGURE 2: Gauss-Seidel Semi-Convergence ---
    iters = np.arange(1, max_iter + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(iters, gs_errs, "b-", lw=1.7, label="Gauss–Seidel relative $L_2$ error")
    axes[0].scatter([k_opt], [gs_errs[k_opt - 1]], color="green", zorder=5, label=f"Oracle best $k^*={k_opt}$ ({gs_errs[k_opt - 1]:.1f}%)")
    axes[0].axhline(err_naive_pct, color="red", ls="--", lw=1.3, label=f"Unregularized $x_{{\\mathrm{{naive}}}}$ ({err_naive_pct:.1e}%)")
    axes[0].set_title(f"Gauss–Seidel Semi-Convergence ($\\rho(G_{{\\mathrm{{GS}}}})={rho_gs:.6f}$)")
    axes[0].set_xlabel("Iteration $k$")
    axes[0].set_ylabel("Relative $L_2$ Error (%) (log scale)")
    axes[0].legend(fontsize=8.0)
    axes[0].grid(True, which="both", ls="--", alpha=0.4)

    axes[1].semilogy(iters, gs_res, "m-", lw=1.7, label="Relative residual $\\|Ax^{(k)}-b^\\delta\\|_2/\\|b^\\delta\\|_2$")
    axes[1].axhline(delta_noisy_pct, color="k", ls="--", lw=1.3, label=f"Noise floor $\\|\\eta\\|_2/\\|b^\\delta\\|_2={delta_noisy_pct:.2f}$%")
    axes[1].axvline(k_opt, color="green", ls=":", lw=1.4, label=f"Oracle best iterate $k^*={k_opt}$")
    axes[1].set_title("Residual Drop Past the Noise Floor")
    axes[1].set_xlabel("Iteration $k$")
    axes[1].set_ylabel("Relative Residual (%) (log scale)")
    axes[1].legend(fontsize=8.0)
    axes[1].grid(True, which="both", ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("figures/fig2_gs_semiconvergence.png", dpi=300)
    plt.close()

    # --- FIGURE 3: L-Curve & Signal Reconstruction ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(res_norms, sol_norms, "b-", lw=1.7, label="L-curve ($\\alpha \\in [10^{-12}, 10^2]$)")
    axes[0].scatter([res_mor], [np.linalg.norm(x_mor)], color="red", s=55, zorder=5, label=f"Morozov ($\\alpha_M={alpha_mor:.2e}$)")
    axes[0].scatter([res_lc], [np.linalg.norm(x_lc)], color="green", marker="^", s=65, zorder=5, label=f"L-curve ($\\alpha_L={alpha_lc:.2e}$)")
    axes[0].axvline(eta_norm, color="gray", ls="--", lw=1.2, label="Known $\\|\\eta\\|_2$")
    axes[0].set_title("Tikhonov L-Curve Parameter Selection")
    axes[0].set_xlabel("Residual Norm $\\|Ax_\\alpha - b^\\delta\\|_2$ (log scale)")
    axes[0].set_ylabel("Solution Norm $\\|x_\\alpha\\|_2$ (log scale)")
    axes[0].legend(fontsize=8.0)
    axes[0].grid(True, which="both", ls="--", alpha=0.4)

    axes[1].plot(t, x_true, "k-", lw=2.0, label="True signal $x_{\\mathrm{true}}$")
    axes[1].plot(t, b_noisy, "o", color="gray", ms=2.5, alpha=0.5, label="Blurred noisy $b^\\delta$")
    axes[1].plot(t, x_gs_opt, "c:", lw=1.7, label=f"GS oracle $k^*={k_opt}$ ({gs_errs[k_opt - 1]:.1f}%)")
    axes[1].plot(t, x_mor, "r-", lw=1.6, label=f"Morozov ({err_mor:.1f}%)")
    axes[1].plot(t, x_lc, "g--", lw=1.5, label=f"L-curve ({err_lc:.1f}%)")
    axes[1].set_title("1D Deblurring Prototype (Naive Error Excluded)")
    axes[1].set_xlabel("Domain $t \\in [0, 1]$")
    axes[1].set_ylabel("Signal Amplitude")
    axes[1].legend(fontsize=7.8)
    axes[1].grid(True, ls="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("figures/fig3_tikhonov_reconstruction.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()