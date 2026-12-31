import numpy as np
import matplotlib.pyplot as plt
import argparse
import math
from ridge_regression import generate_linear_data, ridge_gd_with_tracking

def theoretical_lower_bound_sample_size_t2(ns,m, weight_decay, eta, epsilon, nu_square):
    """
    Returns ln(((m-n)*nu2)/(8*m*epsilon)) / (4*eta*lambda) as a function of n.
    """

    output = []
    for n in ns:
        if m<=n:
            raise ValueError(f"Need m > n but got m={m}, n={n}")

        arg = ((m-n) * nu_square) / (8.0 * m * epsilon)
        if arg <= 0:
            raise ValueError(f"Log argument must be positive but got {arg}")

        val = math.log(arg) / (4.0 * eta * weight_decay)
        output.append(val)
    return output

def theoretical_lower_bound_width_t2(ms, n, weight_decay, eta, epsilon, nu_square):
    """
    Returns ln(((m-n)*nu2)/(8*m*epsilon)) / (4*eta*lambda) as a function of m.
    """
    output = []
    for m in ms:
        if m <= n:
            raise ValueError(f"Need m > n but got m={m}, n={n}")

        arg = ((m-n) * nu_square) / (8.0 * m * epsilon)
        if arg <= 0:
            raise ValueError(f"Log argument must be positive but got {arg}")

        val = math.log(arg) / (4.0 * eta * weight_decay)
        output.append(val)
    return output

def lambda_min_positive_gram(Phi: np.ndarray, tol: float = 1e-12) -> float:
    """
    Returns λ_min^+(Phi^T Phi): the smallest eigenvalue strictly > tol.
    """
    G = Phi.T @ Phi
    eigs = np.linalg.eigvalsh(G)
    pos = eigs[eigs > tol]
    if pos.size == 0:
        raise ValueError("Phi^T Phi has no positive eigenvalues (rank 0 under given tol).")
    return float(pos[0])

def theoretical_upper_bound_t1(n, m, eta, epsilon, nu_square, lambda_min_pos):
    """
    Returns n * ln(m*nu_square/epsilon) / (2*eta*lambda_min^+(X^T X)) as a function of n.
    """
    arg = (m * nu_square) / epsilon
    if arg <= 0:
        raise ValueError(f"Log argument must be positive but got {arg}")

    const = math.log(arg) / (2.0 * eta * lambda_min_pos)
    return n * const

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparameter", type=str, help="which hyperparameter to check")
    parser.add_argument("mode", type=str, help="to train or to evaluate")
    args = parser.parse_args()

    t1s_adr = ""
    t2s_adr = ""
    t1s_theory_adr = ""
    if args.hyperparameter == "sample_size":

        t1s_adr = f"optimization_data/additional_exprs/sample_size_quantitative_t1s.npy"
        t2s_adr = f"optimization_data/additional_exprs/sample_size_quantitative_t2s.npy"
        t1s_theory_adr = f"optimization_data/additional_exprs/sample_size_theory_t1s.npy"
        plot_adr1 = "plots/additional_exprs/sample_size_quantitative_t1.png"
        plot_adr2 = "plots/additional_exprs/sample_size_quantitative_t2.png"

        seed_theta_star = 0
        seed_train = 1
        seed_test = 2
        n_trials = 20
        max_steps = 3000000

        n_test = 2000
        m = 1000
        weight_decay = 1e-4
        epsilon = 0.01
        step_size = 1

        sample_sizes = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900]

        if args.mode == "train":

            t1s_matrix = np.zeros([len(sample_sizes), n_trials])
            t2s_matrix = np.zeros([len(sample_sizes), n_trials])
            t1s_theory_matrix = np.zeros([len(sample_sizes), n_trials])
            for sample_size_id in range(len(sample_sizes)):
                n_train = sample_sizes[sample_size_id]
                print(f"Using sample size: {n_train}:")
                t1s = []
                t2s = []
                t1s_theory = []
                for trial in range(n_trials):
                    rng_theta_star = np.random.default_rng(seed_theta_star)
                    theta_star = rng_theta_star.normal(0.0, 1.0, size=m)
                    theta_star_norm = np.linalg.norm(theta_star)
                    theta_star /= theta_star_norm

                    X_train, y_train = generate_linear_data(
                        n_train, m, theta_star, seed=seed_train
                    )
                    X_test, y_test = generate_linear_data(
                        n_test, m, theta_star, seed=seed_test
                    )

                    w_hat, hist = ridge_gd_with_tracking(
                        X_train, y_train,
                        X_test, y_test,
                        weight_decay=weight_decay,
                        epsilon=epsilon,
                        max_steps=max_steps,
                        step_size=step_size,
                        verbose=False
                    )

                    t1 = hist['t1_train_epsilon']
                    t1s.append(t1)
                    t2 = hist['t2_test_epsilon']
                    t2s.append(t2)

                    print("\n==============================")
                    print("test ID:", trial+1)
                    print("t1:", t1)
                    print("t2:", t2)

                    seed_theta_star += 1000
                    seed_train += 1000
                    seed_test += 1000

                    lambda_min_pos = lambda_min_positive_gram(X_train)
                    theoretical_upper_bound = theoretical_upper_bound_t1(n=n_train, m=m, eta=step_size,
                                                                         epsilon=epsilon, nu_square=1,
                                                                         lambda_min_pos=lambda_min_pos)
                    t1s_theory.append(theoretical_upper_bound)

                t1s_matrix[sample_size_id, :] = t1s
                t2s_matrix[sample_size_id, :] = t2s
                t1s_theory_matrix[sample_size_id, :] = t1s_theory

            np.save(t1s_adr, t1s_matrix)
            np.save(t2s_adr, t2s_matrix)
            np.save(t1s_theory_adr, t1s_theory_matrix)

        elif args.mode == "evaluate":

                t1s_matrix = np.load(t1s_adr)
                t1s_mean = np.mean(t1s_matrix, axis=1)
                t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))
                t2s_matrix = np.load(t2s_adr)
                t2s_mean = np.mean(t2s_matrix, axis=1)
                t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))
                t1s_theory_matrix = np.load(t1s_theory_adr)
                t1s_theory_mean = np.mean(t1s_theory_matrix, axis=1)
                t1s_theory_std = np.sqrt(np.var(t1s_theory_matrix, axis=1))

                plt.figure(figsize=(6, 4))
                plt.errorbar(sample_sizes, t1s_mean, yerr=t1s_std,
                             fmt='x-', capsize=4, ecolor='green', elinewidth=1, label=r"$t_1$ empirical")
                plt.errorbar(sample_sizes, t1s_theory_mean, yerr=t1s_theory_std,
                             fmt='o-', capsize=4, ecolor='red', elinewidth=1, label=r"$t_1$ theory")

                plt.xscale("log", base=2)
                plt.xlabel(r"sample size $n$", fontsize=15)
                plt.yscale("log", base=2)
                plt.ylabel("training steps", fontsize=15)
                plt.title(r"Dependence on $n$", fontsize=15)
                plt.grid(True, which="both", linestyle="--", alpha=0.5)
                plt.tick_params(axis='both', labelsize=12)
                plt.tight_layout()
                plt.legend(fontsize=15)
                plt.savefig(plot_adr1)

                theoretical_predictions = theoretical_lower_bound_sample_size_t2(ns=sample_sizes, m=m,
                                                                                 weight_decay=weight_decay,
                                                                                 eta=step_size, epsilon=epsilon,
                                                                                 nu_square=1)

                plt.figure(figsize=(6, 4))
                plt.errorbar(sample_sizes, t2s_mean, yerr=t2s_std,
                             fmt='x-', capsize=4, ecolor='green', elinewidth=1, label=r"$t_2$ empirical")
                plt.errorbar(sample_sizes, theoretical_predictions,
                             fmt='o-', capsize=4, ecolor='red', elinewidth=1, label=r"$t_2$ theory")

                ax = plt.gca()
                ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                formatter = ax.yaxis.get_major_formatter()
                formatter.set_useMathText(True)

                plt.xlabel(r"sample size $n$", fontsize=15)
                plt.ylabel("training steps", fontsize=15)
                plt.title(r"Dependence on $n$", fontsize=15)
                plt.grid(True, which="both", linestyle="--", alpha=0.5)
                plt.tick_params(axis='both', labelsize=12)
                plt.tight_layout()
                plt.legend(fontsize=15)
                plt.savefig(plot_adr2)

    if args.hyperparameter == "width":

        t1s_adr = f"optimization_data/additional_exprs/width_quantitative_t1s.npy"
        t2s_adr = f"optimization_data/additional_exprs/width_quantitative_t2s.npy"
        t1s_theory_adr = f"optimization_data/additional_exprs/width_theory_t1s.npy"
        plot_adr1 = "plots/additional_exprs/width_quantitative_t1.png"
        plot_adr2 = "plots/additional_exprs/width_quantitative_t2.png"

        seed_theta_star = 0
        seed_train = 1
        seed_test = 2
        n_trials = 20
        max_steps = 3000000

        n_test = 2000
        n_train = 200
        weight_decay = 1e-4
        epsilon = 0.01
        step_size = 1

        widths = [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600]

        if args.mode == "train":

            t1s_matrix = np.zeros([len(widths), n_trials])
            t2s_matrix = np.zeros([len(widths), n_trials])
            t1s_theory_matrix = np.zeros([len(widths), n_trials])
            for width_id in range(len(widths)):
                m = widths[width_id]
                print(f"Using width: {m}:")
                t1s = []
                t2s = []
                t1s_theory = []
                for trial in range(n_trials):
                    rng_theta_star = np.random.default_rng(seed_theta_star)
                    theta_star = rng_theta_star.normal(0.0, 1.0, size=m)
                    theta_star_norm = np.linalg.norm(theta_star)
                    theta_star /= theta_star_norm

                    X_train, y_train = generate_linear_data(
                        n_train, m, theta_star, seed=seed_train
                    )
                    X_test, y_test = generate_linear_data(
                        n_test, m, theta_star, seed=seed_test
                    )

                    w_hat, hist = ridge_gd_with_tracking(
                        X_train, y_train,
                        X_test, y_test,
                        weight_decay=weight_decay,
                        epsilon=epsilon,
                        max_steps=max_steps,
                        step_size=step_size,
                        verbose=False
                    )

                    t1 = hist['t1_train_epsilon']
                    t1s.append(t1)
                    t2 = hist['t2_test_epsilon']
                    t2s.append(t2)

                    print("\n==============================")
                    print("test ID:", trial+1)
                    print("t1:", t1)
                    print("t2:", t2)

                    seed_theta_star += 1000
                    seed_train += 1000
                    seed_test += 1000

                    lambda_min_pos = lambda_min_positive_gram(X_train)
                    theoretical_upper_bound = theoretical_upper_bound_t1(n=n_train, m=m, eta=step_size,
                                                                         epsilon=epsilon, nu_square=1,
                                                                         lambda_min_pos=lambda_min_pos)
                    t1s_theory.append(theoretical_upper_bound)

                t1s_matrix[width_id, :] = t1s
                t2s_matrix[width_id, :] = t2s
                t1s_theory_matrix[width_id, :] = t1s_theory

            np.save(t1s_adr, t1s_matrix)
            np.save(t2s_adr, t2s_matrix)
            np.save(t1s_theory_adr, t1s_theory_matrix)

        elif args.mode == "evaluate":

            t1s_matrix = np.load(t1s_adr)
            t1s_mean = np.mean(t1s_matrix, axis=1)
            t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))
            t2s_matrix = np.load(t2s_adr)
            t2s_mean = np.mean(t2s_matrix, axis=1)
            t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))
            t1s_theory_matrix = np.load(t1s_theory_adr)
            t1s_theory_mean = np.mean(t1s_theory_matrix, axis=1)
            t1s_theory_std = np.sqrt(np.var(t1s_theory_matrix, axis=1))

            plt.figure(figsize=(6, 4))
            plt.errorbar(widths, t1s_mean, yerr=t1s_std,
                         fmt='x-', capsize=4, ecolor='green', elinewidth=1, label=r"$t_1$ empirical")
            plt.errorbar(widths, t1s_theory_mean, yerr=t1s_theory_std,
                         fmt='o-', capsize=4, ecolor='red', elinewidth=1, label=r"$t_1$ theory")

            plt.xlabel(r"width $m$", fontsize=15)
            plt.ylabel("training steps", fontsize=15)
            plt.title(r"Dependence on $m$", fontsize=15)
            plt.grid(True, which="both", linestyle="--", alpha=0.5)
            plt.tick_params(axis='both', labelsize=12)
            plt.tight_layout()
            plt.legend(fontsize=15)
            plt.savefig(plot_adr1)

            theoretical_predictions = theoretical_lower_bound_width_t2(ms=widths, n=n_train,
                                                                       weight_decay=weight_decay,
                                                                       eta=step_size, epsilon=epsilon,
                                                                       nu_square=1)

            plt.figure(figsize=(6, 4))
            plt.errorbar(widths, t2s_mean, yerr=t2s_std,
                         fmt='x-', capsize=4, ecolor='green', elinewidth=1, label=r"$t_2$ empirical")
            plt.errorbar(widths, theoretical_predictions,
                         fmt='o-', capsize=4, ecolor='red', elinewidth=1, label=r"$t_2$ theory")

            ax = plt.gca()
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            formatter = ax.yaxis.get_major_formatter()
            formatter.set_useMathText(True)

            plt.xlabel(r"width $m$", fontsize=15)
            plt.ylabel("training steps", fontsize=15)
            plt.title(r"Dependence on $m$", fontsize=15)
            plt.grid(True, which="both", linestyle="--", alpha=0.5)
            plt.tick_params(axis='both', labelsize=12)
            plt.tight_layout()
            plt.legend(fontsize=15)
            plt.savefig(plot_adr2)