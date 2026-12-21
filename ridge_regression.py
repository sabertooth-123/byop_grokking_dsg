import numpy as np
import matplotlib.pyplot as plt
import argparse
import math
from matplotlib.ticker import FuncFormatter
from helper_functions import ten_power_formatter, two_power_formatter


def generate_linear_data(n, m, theta_star, seed=0):
    """
    Generate data for linear regression:
    x ~ N(0, (1/d) I_d), y = x^T theta_star
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0/np.sqrt(m), size=(n, m))
    y = X @ theta_star
    return X, y


def ridge_gd_with_tracking(
    X_train, y_train,
    X_test, y_test,
    weight_decay = 1e-3,
    epsilon = 0.01,
    max_steps = 1000000,
    step_size = None,
    verbose = True
):
    """
    Run GD on ridge objective:
        (1/2n) ||Xw - y||^2 + (weight_decay / 2) ||w||^2
    and track the un-regularized MSE loss on train/test datasets.
    """
    n, m = X_train.shape
    rng_weights = np.random.default_rng(seed=100)
    w = rng_weights.normal(loc=0.0, scale=1, size=m)
    # print(f"initialization norm is {np.linalg.norm(w)}")

    # If step size not given, choose a safe one using spectral norm
    if step_size is None:
        sigma_max = np.linalg.norm(X_train, 2)  # largest singular value
        L = (sigma_max ** 2) / n + weight_decay  # global Lipschitz constant
        step_size = 1.0 / (2.0 * L)

    # Define the un-regularized mean squared error
    def unreg_mse(X, y, w):
        resid = X @ w - y
        return np.mean(resid ** 2)

    train_losses = []
    test_losses = []

    t1 = None  # first step when training MSE <= epsilon
    t2 = None  # first step when test MSE <= epsilon
    for t in range(max_steps + 1):
        train_mse = unreg_mse(X_train, y_train, w)
        test_mse = unreg_mse(X_test, y_test, w)
        train_losses.append(train_mse)
        test_losses.append(test_mse)

        # Check thresholds for t1, t2 (count steps as number of updates so far)
        if t1 is None and train_mse <= epsilon:
            t1 = t
        if t2 is None and test_mse <= epsilon:
            t2 = t

        if verbose and t % 1000 == 0:
            print(f"Step {t:5d}: train MSE = {train_mse:.6f}, test MSE = {test_mse:.6f}")

        # Stop early if both have hit epsilon and we are not at t=0
        if t >= 1 and t1 is not None and t2 is not None:
            break

        grad = (X_train.T @ (X_train @ w - y_train)) / n + weight_decay * w
        w = w - step_size * grad

    history = {
        "train_losses": np.array(train_losses),
        "test_losses": np.array(test_losses),
        "t1_train_epsilon": t1,
        "t2_test_epsilon": t2,
        "step_size": step_size,
    }
    return w, history


def ridge_gd_with_tracking_scaling(
    X_train, y_train,
    X_test, y_test,
    ini_scale = 1,
    weight_decay = 1e-3,
    epsilon = 0.01,
    max_steps = 1000000,
    step_size = None,
    verbose = True
):
    """
    Run GD on ridge objective:
        (1/2n) ||Xw - y||^2 + (weight_decay / 2) ||w||^2
    and track the un-regularized MSE loss on train/test datasets.
    """
    n, m = X_train.shape
    rng_weights = np.random.default_rng(seed=100)
    w = rng_weights.normal(loc=0.0, scale=ini_scale, size=m)

    # If step size not given, choose a safe one using spectral norm
    if step_size is None:
        sigma_max = np.linalg.norm(X_train, 2)  # largest singular value
        L = (sigma_max ** 2) / n + weight_decay  # global Lipschitz constant
        step_size = 1.0 / (2.0 * L)

    # Define the un-regularized mean squared error
    def unreg_mse(X, y, w):
        resid = X @ w - y
        return np.mean(resid ** 2)

    train_losses = []
    test_losses = []

    t1 = None  # first step when training MSE <= epsilon
    t2 = None  # first step when test MSE <= epsilon

    for t in range(max_steps + 1):
        train_mse = unreg_mse(X_train, y_train, w)
        test_mse = unreg_mse(X_test, y_test, w)
        train_losses.append(train_mse)
        test_losses.append(test_mse)

        # Check thresholds for t1, t2 (count steps as number of updates so far)
        if t1 is None and train_mse <= epsilon:
            t1 = t
        if t2 is None and test_mse <= epsilon:
            t2 = t

        if verbose and t % 1000 == 0:
            print(f"Step {t:5d}: train MSE = {train_mse:.6f}, test MSE = {test_mse:.6f}")

        # Stop early if both have hit epsilon and we are not at t=0
        if t >= 1 and t1 is not None and t2 is not None:
            break

        grad = (X_train.T @ (X_train @ w - y_train)) / n + weight_decay * w
        w = w - step_size * grad

    history = {
        "train_losses": np.array(train_losses),
        "test_losses": np.array(test_losses),
        "t1_train_epsilon": t1,
        "t2_test_epsilon": t2,
        "step_size": step_size,
    }
    return w, history


def theoretical_lower_bound_weight_decay_t2(lambdas, n, m, eta, epsilon, nu_square):
    """
    Returns ln(((m-n)*nu2)/(m*epsilon)) / (eta*lambda) as a function of lambda.
    """
    arg = ((m - n) * nu_square) / (8.0 * m * epsilon)
    if arg <= 0:
        raise ValueError(f"Log argument must be positive but got {arg}")

    output = []
    for weight_decay in lambdas:
        val = math.log(arg) / (2.02 * eta * weight_decay)
        output.append(val)
    return output


def theoretical_lower_bound_sample_size_t2(ns, m, weight_decay, eta, epsilon, nu_square):
    """
    Returns ln(((m-n)*nu2)/(m*epsilon)) / (eta*lambda) as a function of n.
    """
    output = []
    for n in ns:
        if m <= n:
            raise ValueError(f"Need m > n but got m={m}, n={n}")

        arg = ((m-n) * nu_square) / (8.0 * m * epsilon)
        if arg <= 0:
            raise ValueError(f"Log argument must be positive but got {arg}")

        val = math.log(arg) / (2.02 * eta * weight_decay)
        output.append(val)
    return output


def theoretical_lower_bound_width_t2(ms, n, weight_decay, eta, epsilon, nu_square):
    """
    Returns ln(((m-n)*nu2)/(m*epsilon)) / (eta*lambda) as a function of m.
    """
    output = []
    for m in ms:
        if m <= n:
            raise ValueError(f"Need m > n but got m={m}, n={n}")

        arg = ((m-n) * nu_square) / (8.0 * m * epsilon)
        if arg <= 0:
            raise ValueError(f"Log argument must be positive but got {arg}")

        val = math.log(arg) / (2.02 * eta * weight_decay)
        output.append(val)
    return output


def theoretical_lower_bound_initialization_t2(nu_squares, n, m, weight_decay, eta, epsilon):
    """
    Returns ln(((m-n)*nu2)/(m*epsilon)) / (eta*lambda) as a function of nu_square.
    """
    output = []
    for nu_square in nu_squares:
        arg = ((m-n) * nu_square) / (8.0 * m * epsilon)
        if arg <= 0:
            raise ValueError(f"Log argument must be positive but got {arg}")

        val = math.log(arg) / (2.02 * eta * weight_decay)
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
    Returns n * ln(m*nu_square/epsilon) / (eta*lambda_min^+(X^T X)) as a function of n.
    """
    arg = (14 * m * nu_square) / epsilon
    if arg <= 0:
        raise ValueError(f"Log argument must be positive but got {arg}")

    bound = n * math.log(arg) / (2.0 * eta * lambda_min_pos)
    return bound


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparameter", type=str, help="which hyperparameter to check")
    parser.add_argument("mode", type=str, help="to train or to evaluate")
    args = parser.parse_args()

    n_train = 100         # training sample size
    n_test = 2000         # test sample size
    m = 1000               # feature dimension
    weight_decay = 1e-4   # ridge regularization parameter
    epsilon = 0.01        # target MSE threshold
    max_steps = 3000000   # max training steps
    step_size = 1         # GD step size
    seed_theta_star = 0
    seed_train = 1
    seed_test = 2
    n_trials = 10         # number of independent tests

    t_diffs_adr = ""
    t1s_adr = ""
    t2s_adr = ""
    if args.hyperparameter == "regularization":
        t_diffs_adr = "optimization_data/ridge_regression/regularization_t_diffs.npy"
        t1s_adr = f"optimization_data/ridge_regression/regularization_t1s.npy"
        t2s_adr = f"optimization_data/ridge_regression/regularization_t2s.npy"
        t1s_theory_adr = f"optimization_data/ridge_regression/regularization_t1s_theory.npy"
        plot_adr = "plots/ridge_regression/ridge_regularization.png"

        # weight_decays = np.logspace(-6, -2, num=5)  # from 1e-6 to 1e-2
        weight_decays = [1e-6 * (2**k) for k in range(1, 6)]
        if args.mode == "train":
            t_diffs_matrix = np.zeros([len(weight_decays), n_trials])
            t1s_matrix = np.zeros([len(weight_decays), n_trials])
            t2s_matrix = np.zeros([len(weight_decays), n_trials])
            t1s_theory_matrix = np.zeros([len(weight_decays), n_trials])

            for weight_decay_id in range(len(weight_decays)):
                weight_decay = weight_decays[weight_decay_id]
                print(f"Using weight decay: {weight_decay}:")
                t_diffs = []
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
                    t2 = hist['t2_test_epsilon']
                    t1s.append(t1)
                    t2s.append(t2)

                    print("\n==============================")
                    print("test ID:", trial + 1)
                    print("t1:", t1)
                    print("t2:", t2)

                    if t1 is None or t2 is None:
                        t_diffs.append(np.nan)
                    else:
                        t_diffs.append(t2 - t1)

                    lambda_min_pos = lambda_min_positive_gram(X_train)
                    theoretical_upper_bound = theoretical_upper_bound_t1(n=n_train, m=m, eta=step_size,
                                                                         epsilon=epsilon, nu_square=1,
                                                                         lambda_min_pos=lambda_min_pos)
                    t1s_theory.append(theoretical_upper_bound)

                    seed_theta_star += 1000
                    seed_train += 1000
                    seed_test += 1000

                t_diffs_matrix[weight_decay_id, :] = t_diffs
                t1s_matrix[weight_decay_id, :] = t1s
                t2s_matrix[weight_decay_id, :] = t2s
                t1s_theory_matrix[weight_decay_id, :] = t1s_theory

            np.save(t_diffs_adr, t_diffs_matrix)
            np.save(t1s_adr, t1s_matrix)
            np.save(t2s_adr, t2s_matrix)
            np.save(t1s_theory_adr, t1s_theory_matrix)

        elif args.mode == "evaluate":
            t1s_matrix = np.load(t1s_adr)
            t2s_matrix = np.load(t2s_adr)
            t1s_theory_matrix = np.load(t1s_theory_adr)

            t1s_mean = np.mean(t1s_matrix, axis=1)
            t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))
            t2s_mean = np.mean(t2s_matrix, axis=1)
            t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))
            t1s_theory_mean = np.mean(t1s_theory_matrix, axis=1)
            t1s_theory_std = np.sqrt(np.var(t1s_theory_matrix, axis=1))

            theoretical_predictions = theoretical_lower_bound_weight_decay_t2(lambdas=weight_decays, n=n_train,
                                                                              m=m, eta=step_size,
                                                                              epsilon=epsilon, nu_square=1)

            plt.figure(figsize=(6, 4))
            plt.errorbar(weight_decays, t1s_mean, yerr=t1s_std,
                         fmt='x-', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ empirical")
            plt.errorbar(weight_decays, t1s_theory_mean, yerr=t1s_theory_std,
                         fmt='x--', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ theory")
            plt.errorbar(weight_decays, t2s_mean, yerr=t2s_std,
                         fmt='o-', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ empirical")
            plt.errorbar(weight_decays, theoretical_predictions,
                         fmt='o--', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ theory")

            plt.xscale("log", base=2)
            plt.xlabel(r"weight decay $\lambda$", fontsize=15)
            plt.yscale("log", base=2)
            plt.ylabel("training steps", fontsize=15)
            plt.title(r"Dependence on $\lambda$", fontsize=15)
            plt.grid(True, which="both", linestyle="--", linewidth=2, alpha=0.8)
            plt.tick_params(axis='both', labelsize=12)
            plt.tight_layout()
            plt.legend(fontsize=12)
            plt.savefig(plot_adr)

    elif args.hyperparameter == "sample_size":
        t_diffs_adr = "optimization_data/ridge_regression/sample_size_t_diffs.npy"
        t1s_adr = f"optimization_data/ridge_regression/sample_size_t1s.npy"
        t2s_adr = f"optimization_data/ridge_regression/sample_size_t2s.npy"
        t1s_theory_adr = f"optimization_data/ridge_regression/sample_size_t1s_theory.npy"
        plot_adr = "plots/ridge_regression/ridge_sample_size.png"

        m = 1000
        sample_sizes = [10, 20, 40, 80, 160]
        if args.mode == "train":
            t_diffs_matrix = np.zeros([len(sample_sizes), n_trials])
            t1s_matrix = np.zeros([len(sample_sizes), n_trials])
            t2s_matrix = np.zeros([len(sample_sizes), n_trials])
            t1s_theory_matrix = np.zeros([len(sample_sizes), n_trials])

            for sample_size_id in range(len(sample_sizes)):
                n_train = sample_sizes[sample_size_id]
                print(f"Using sample size: {n_train}:")
                t_diffs = []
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
                    t2 = hist['t2_test_epsilon']
                    t1s.append(t1)
                    t2s.append(t2)

                    print("\n==============================")
                    print("test ID:", trial + 1)
                    print("t1:", t1)
                    print("t2:", t2)

                    if t1 is None or t2 is None:
                        t_diffs.append(np.nan)
                    else:
                        t_diffs.append(t2 - t1)

                    lambda_min_pos = lambda_min_positive_gram(X_train)
                    theoretical_upper_bound = theoretical_upper_bound_t1(n=n_train, m=m, eta=step_size,
                                                                         epsilon=epsilon, nu_square=1,
                                                                         lambda_min_pos=lambda_min_pos)
                    t1s_theory.append(theoretical_upper_bound)

                    seed_theta_star += 1000
                    seed_train += 1000
                    seed_test += 1000

                t_diffs_matrix[sample_size_id, :] = t_diffs
                t1s_matrix[sample_size_id, :] = t1s
                t2s_matrix[sample_size_id, :] = t2s
                t1s_theory_matrix[sample_size_id, :] = t1s_theory

            np.save(t_diffs_adr, t_diffs_matrix)
            np.save(t1s_adr, t1s_matrix)
            np.save(t2s_adr, t2s_matrix)
            np.save(t1s_theory_adr, t1s_theory_matrix)

        elif args.mode == "evaluate":
            t1s_matrix = np.load(t1s_adr)
            t2s_matrix = np.load(t2s_adr)
            t1s_theory_matrix = np.load(t1s_theory_adr)

            t1s_mean = np.mean(t1s_matrix, axis=1)
            t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))
            t2s_mean = np.mean(t2s_matrix, axis=1)
            t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))
            t1s_theory_mean = np.mean(t1s_theory_matrix, axis=1)
            t1s_theory_std = np.sqrt(np.var(t1s_theory_matrix, axis=1))

            theoretical_predictions = theoretical_lower_bound_sample_size_t2(ns=sample_sizes, m=m,
                                                                             weight_decay=weight_decay,
                                                                             eta=step_size, epsilon=epsilon,
                                                                             nu_square=1)

            plt.figure(figsize=(6, 4))
            plt.errorbar(sample_sizes, t1s_mean, yerr=t1s_std,
                         fmt='x-', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ empirical")
            plt.errorbar(sample_sizes, t1s_theory_mean, yerr=t1s_theory_std,
                         fmt='x--', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ theory")
            plt.errorbar(sample_sizes, t2s_mean, yerr=t2s_std,
                         fmt='o-', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ empirical")
            plt.errorbar(sample_sizes, theoretical_predictions,
                         fmt='o--', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ theory")

            plt.xscale("log", base=2)
            plt.xlabel(r"sample size $n$", fontsize=15)

            plt.yscale("log", base=2)
            plt.ylabel("training steps", fontsize=15)
            plt.title(r"Dependence on $n$", fontsize=15)
            plt.grid(True, which="both", linestyle="--", linewidth=2, alpha=0.8)
            plt.tick_params(axis='both', labelsize=12)
            plt.tight_layout()
            plt.legend(fontsize=12)
            plt.savefig(plot_adr)

    elif args.hyperparameter == "width":
        t_diffs_adr = "optimization_data/ridge_regression/width_t_diffs.npy"
        t1s_adr = f"optimization_data/ridge_regression/width_t1s.npy"
        t2s_adr = f"optimization_data/ridge_regression/width_t2s.npy"
        t1s_theory_adr = f"optimization_data/ridge_regression/width_t1s_theory.npy"
        plot_adr = "plots/ridge_regression/ridge_width.png"

        widths = [1000, 1500, 2000, 2500, 3000]
        if args.mode == "train":
            t_diffs_matrix = np.zeros([len(widths), n_trials])
            t1s_matrix = np.zeros([len(widths), n_trials])
            t2s_matrix = np.zeros([len(widths), n_trials])
            t1s_theory_matrix = np.zeros([len(widths), n_trials])

            for width_id in range(len(widths)):
                m = widths[width_id]
                print(f"Using input dimension: {m} and training sample size: {n_train}")

                t_diffs = []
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
                    t2 = hist['t2_test_epsilon']
                    t1s.append(t1)
                    t2s.append(t2)

                    print("\n==============================")
                    print("test ID:", trial + 1)
                    print("t1:", t1)
                    print("t2:", t2)

                    if t1 is None or t2 is None:
                        t_diffs.append(np.nan)
                    else:
                        t_diffs.append(t2 - t1)

                    lambda_min_pos = lambda_min_positive_gram(X_train)
                    theoretical_upper_bound = theoretical_upper_bound_t1(n=n_train, m=m, eta=step_size,
                                                                         epsilon=epsilon, nu_square=1,
                                                                         lambda_min_pos=lambda_min_pos)
                    t1s_theory.append(theoretical_upper_bound)

                    seed_theta_star += 1000
                    seed_train += 1000
                    seed_test += 1000

                t_diffs_matrix[width_id, :] = t_diffs
                t1s_matrix[width_id, :] = t1s
                t2s_matrix[width_id, :] = t2s
                t1s_theory_matrix[width_id, :] = t1s_theory

            np.save(t_diffs_adr, t_diffs_matrix)
            np.save(t1s_adr, t1s_matrix)
            np.save(t2s_adr, t2s_matrix)
            np.save(t1s_theory_adr, t1s_theory_matrix)

        elif args.mode == "evaluate":
            t1s_matrix = np.load(t1s_adr)
            t2s_matrix = np.load(t2s_adr)
            t1s_theory_matrix = np.load(t1s_theory_adr)

            t1s_mean = np.mean(t1s_matrix, axis=1)
            t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))
            t2s_mean = np.mean(t2s_matrix, axis=1)
            t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))
            t1s_theory_mean = np.mean(t1s_theory_matrix, axis=1)
            t1s_theory_std = np.sqrt(np.var(t1s_theory_matrix, axis=1))

            theoretical_predictions = theoretical_lower_bound_width_t2(ms=widths, n=n_train,
                                                                       weight_decay=weight_decay,
                                                                       eta=step_size, epsilon=epsilon,
                                                                       nu_square=1)

            plt.figure(figsize=(6, 4))
            plt.errorbar(widths, t1s_mean, yerr=t1s_std,
                         fmt='x-', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ empirical")
            plt.errorbar(widths, t1s_theory_mean, yerr=t1s_theory_std,
                         fmt='x--', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ theory")
            plt.errorbar(widths, t2s_mean, yerr=t2s_std,
                         fmt='o-', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ empirical")
            plt.errorbar(widths, theoretical_predictions,
                         fmt='o--', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ theory")

            # plt.xscale("log", base=2)
            plt.yscale("log", base=2)
            plt.xlabel(r"width $m$", fontsize=15)
            plt.ylabel("training steps", fontsize=15)
            plt.title(r"Dependence on $m$", fontsize=15)
            plt.grid(True, which="both", linestyle="--", linewidth=2, alpha=0.8)
            plt.tick_params(axis='both', labelsize=12)
            plt.tight_layout()
            plt.legend(fontsize=12)
            plt.savefig(plot_adr)

    elif args.hyperparameter == "initialization":
        t_diffs_adr = "optimization_data/ridge_regression/initialization_t_diffs.npy"
        t1s_adr = f"optimization_data/ridge_regression/initialization_t1s.npy"
        t2s_adr = f"optimization_data/ridge_regression/initialization_t2s.npy"
        t1s_theory_adr = f"optimization_data/ridge_regression/initialization_t1s_theory.npy"
        plot_adr = "plots/ridge_regression/ridge_initialization.png"

        ini_scales_squared = [1, 10, 100, 1000, 10000, 100000, 1000000]
        if args.mode == "train":
            t_diffs_matrix = np.zeros([len(ini_scales_squared), n_trials])
            t1s_matrix = np.zeros([len(ini_scales_squared), n_trials])
            t2s_matrix = np.zeros([len(ini_scales_squared), n_trials])
            t1s_theory_matrix = np.zeros([len(ini_scales_squared), n_trials])

            for ini_scale_id in range(len(ini_scales_squared)):
                ini_scale = np.sqrt(ini_scales_squared[ini_scale_id])
                print(f"Using initialization scale: {ini_scale}:")

                t_diffs = []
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

                    w_hat, hist = ridge_gd_with_tracking_scaling(
                        X_train, y_train,
                        X_test, y_test,
                        ini_scale = ini_scale,
                        weight_decay = weight_decay,
                        epsilon = epsilon,
                        max_steps = max_steps,
                        step_size = step_size,
                        verbose = False
                    )

                    t1 = hist['t1_train_epsilon']
                    t2 = hist['t2_test_epsilon']
                    t1s.append(t1)
                    t2s.append(t2)

                    print("\n==============================")
                    print("test ID:", trial + 1)
                    print("t1:", t1)
                    print("t2:", t2)

                    if t1 is None or t2 is None:
                        t_diffs.append(np.nan)
                    else:
                        t_diffs.append(t2 - t1)

                    lambda_min_pos = lambda_min_positive_gram(X_train)
                    theoretical_upper_bound = theoretical_upper_bound_t1(n=n_train, m=m, eta=step_size,
                                                                         epsilon=epsilon, nu_square=ini_scale,
                                                                         lambda_min_pos=lambda_min_pos)
                    t1s_theory.append(theoretical_upper_bound)

                    seed_theta_star += 1000
                    seed_train += 1000
                    seed_test += 1000

                t_diffs_matrix[ini_scale_id, :] = t_diffs
                t1s_matrix[ini_scale_id, :] = t1s
                t2s_matrix[ini_scale_id, :] = t2s
                t1s_theory_matrix[ini_scale_id, :] = t1s_theory

            np.save(t_diffs_adr, t_diffs_matrix)
            np.save(t1s_adr, t1s_matrix)
            np.save(t2s_adr, t2s_matrix)
            np.save(t1s_theory_adr, t1s_theory_matrix)

        elif args.mode == "evaluate":
            t1s_matrix = np.load(t1s_adr)
            t2s_matrix = np.load(t2s_adr)
            t1s_theory_matrix = np.load(t1s_theory_adr)

            t1s_mean = np.mean(t1s_matrix, axis=1)
            t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))
            t2s_mean = np.mean(t2s_matrix, axis=1)
            t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))
            t1s_theory_mean = np.mean(t1s_theory_matrix, axis=1)
            t1s_theory_std = np.sqrt(np.var(t1s_theory_matrix, axis=1))

            theoretical_predictions = theoretical_lower_bound_initialization_t2(nu_squares=ini_scales_squared,
                                                                                n=n_train, m=m,
                                                                                weight_decay=weight_decay,
                                                                                eta=step_size, epsilon=epsilon)

            plt.figure(figsize=(6, 4))
            plt.errorbar(ini_scales_squared, t1s_mean, yerr=t1s_std,
                         fmt='x-', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ empirical")
            plt.errorbar(ini_scales_squared, t1s_theory_mean, yerr=t1s_theory_std,
                         fmt='x--', capsize=4, color='blue', ecolor='green', elinewidth=1, label=r"$t_1$ theory")
            plt.errorbar(ini_scales_squared, t2s_mean, yerr=t2s_std,
                         fmt='o-', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ empirical")
            plt.errorbar(ini_scales_squared, theoretical_predictions,
                         fmt='o--', capsize=4, color='red', ecolor='orange', elinewidth=1, label=r"$t_2$ theory")

            plt.xscale("log", base=10)
            plt.xlabel(r"initialization scale $\nu^2$", fontsize=15)

            ax = plt.gca()
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            formatter = ax.yaxis.get_major_formatter()
            formatter.set_useMathText(True)

            plt.ylabel("training steps", fontsize=15)
            plt.title(r"Dependence on $\nu^2$", fontsize=15)
            plt.minorticks_off()
            plt.grid(True, which="both", linestyle="--", linewidth=2, alpha=0.8)
            plt.tick_params(axis='both', labelsize=12)
            plt.tight_layout()
            plt.legend(fontsize=12)
            plt.savefig(plot_adr)

    else:
        print("Please request for a valid hyperparameter.")