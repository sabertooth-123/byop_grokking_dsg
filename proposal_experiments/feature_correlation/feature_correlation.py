import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import csv


# Import common.py from parent directory
sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from common import (
    N_TRAIN,
    N_TEST,
    M,
    N_TRIALS,
    EPSILON,
    STEP_SIZE,
    WEIGHT_DECAY,
    PLOTS_DIR,
    RESULTS_DIR,
    generate_teacher,
    generate_linear_data,
    ridge_gd_with_tracking,
    grokking_delay,
    bootstrap_ci,
    paired_bootstrap_ci,
    get_trial_seeds
)


# ==========================================
# 1. Experimental configuration
# ==========================================

CORRELATIONS = [0.0, 0.3, 0.6, 0.85]

BASELINE_RHO = 0.0

COLORS = [
    "blue",
    "green",
    "orange",
    "red"
]


# ==========================================
# 2. Create output directories
# ==========================================

plot_dir = PLOTS_DIR / "feature_correlation"

result_dir = RESULTS_DIR / "feature_correlation"

plot_dir.mkdir(parents=True, exist_ok=True)

result_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. Save results to CSV
# ==========================================

def save_csv(rows, filename):

    with open(filename, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 4. Run feature correlation experiment
# ==========================================

def run_experiment():

    results = []

    for trial in range(N_TRIALS):

        print("\n" + "=" * 50)

        print(
            f"Running trial {trial + 1}/{N_TRIALS}"
        )

        print("=" * 50)

        # Generate reproducible seeds
        seeds = get_trial_seeds(trial)

        # Same teacher for all correlation values
        theta_star = generate_teacher(
            m=M,
            seed=seeds["teacher"]
        )

        for rho in CORRELATIONS:

            print(f"\nCorrelation rho = {rho}")

            # Generate correlated training data
            X_train, y_train = generate_linear_data(
                n=N_TRAIN,
                m=M,
                theta_star=theta_star,
                seed=seeds["train"],
                rho=rho
            )

            # Generate correlated test data
            X_test, y_test = generate_linear_data(
                n=N_TEST,
                m=M,
                theta_star=theta_star,
                seed=seeds["test"],
                rho=rho
            )

            # Check gradient descent stability
            gram = X_train @ X_train.T

            largest_eigenvalue = (
                np.linalg.eigvalsh(gram)[-1]
            )

            L = (
                largest_eigenvalue / N_TRAIN
                + WEIGHT_DECAY
            )

            if STEP_SIZE >= 2.0 / L:

                raise ValueError(
                    f"Unstable learning rate for rho={rho}"
                )

            # Train ridge regression model
            w, history, timings = (
                ridge_gd_with_tracking(

                    X_train=X_train,

                    y_train=y_train,

                    theta_star=theta_star,

                    X_test=X_test,

                    y_test=y_test,

                    init_seed=seeds["initialization"],

                    rho=rho,

                    thresholds=[EPSILON],

                    verbose=False
                )
            )

            # Extract memorization time
            t1 = timings[EPSILON]["t1"]

            # Extract generalization times
            t2_test = timings[EPSILON]["t2_test"]

            t2_population = timings[EPSILON][
                "t2_population"
            ]

            t2_isotropic = timings[EPSILON][
                "t2_isotropic"
            ]

            # Calculate grokking delays
            delay_test = grokking_delay(
                t1,
                t2_test
            )

            delay_population = grokking_delay(
                t1,
                t2_population
            )

            delay_isotropic = grokking_delay(
                t1,
                t2_isotropic
            )

            # Store experimental results
            results.append({

                "trial": trial + 1,

                "rho": rho,

                "t1": t1,

                "t2_test": t2_test,

                "t2_population": t2_population,

                "t2_isotropic": t2_isotropic,

                "delay_test": delay_test,

                "delay_population": delay_population,

                "delay_isotropic": delay_isotropic,

                "largest_eigenvalue": largest_eigenvalue,

                "initial_train_loss":
                    history["train_loss"][0],

                "initial_population_loss":
                    history["population_loss"][0],

                "teacher_seed": seeds["teacher"],

                "train_seed": seeds["train"],

                "test_seed": seeds["test"],

                "init_seed": seeds["initialization"]

            })

            print(f"Memorization time = {t1}")

            print(
                f"Test generalization time = {t2_test}"
            )

            print(
                f"Population generalization time = "
                f"{t2_population}"
            )

            print(
                f"Isotropic generalization time = "
                f"{t2_isotropic}"
            )

            print(
                f"Population grokking delay = "
                f"{delay_population}"
            )

            # Save first trial for visualization
            if trial == 0:

                np.savez(
                    result_dir / f"loss_rho_{rho}.npz",

                    train_loss=history["train_loss"],

                    test_loss=history["test_loss"],

                    population_loss=history[
                        "population_loss"
                    ],

                    isotropic_loss=history[
                        "isotropic_loss"
                    ]
                )

            # Save progress after every run
            save_csv(
                results,
                result_dir / "correlation_results.csv"
            )

    return results


# ==========================================
# 5. Extract values for each correlation
# ==========================================

def extract_values(results, rho, metric):

    return np.array([

        row[metric]

        for row in results

        if row["rho"] == rho

    ], dtype=float)


# ==========================================
# 6. Calculate statistical results
# ==========================================

def calculate_statistics(results):

    summary = []

    metrics = [
        "t1",
        "t2_test",
        "t2_population",
        "t2_isotropic",
        "delay_test",
        "delay_population",
        "delay_isotropic"
    ]

    for rho in CORRELATIONS:

        row = {
            "rho": rho
        }

        for metric in metrics:

            values = extract_values(
                results,
                rho,
                metric
            )

            mean, lower, upper = bootstrap_ci(
                values
            )

            row[f"{metric}_mean"] = mean

            row[f"{metric}_lower"] = lower

            row[f"{metric}_upper"] = upper

            row[f"{metric}_std"] = np.std(
                values,
                ddof=1
            )

        summary.append(row)

    save_csv(
        summary,
        result_dir / "correlation_summary.csv"
    )

    return summary


# ==========================================
# 7. Paired bootstrap comparison
# ==========================================

def paired_comparison(results):

    comparisons = []

    metrics = [
        "t1",
        "t2_population",
        "delay_population",
        "t2_isotropic",
        "delay_isotropic"
    ]

    for metric in metrics:

        baseline = extract_values(
            results,
            BASELINE_RHO,
            metric
        )

        for rho in CORRELATIONS:

            if rho == BASELINE_RHO:
                continue

            current = extract_values(
                results,
                rho,
                metric
            )

            mean, lower, upper = paired_bootstrap_ci(
                current,
                baseline
            )

            comparisons.append({

                "rho": rho,

                "baseline": BASELINE_RHO,

                "metric": metric,

                "mean_difference": mean,

                "ci_lower": lower,

                "ci_upper": upper

            })

    save_csv(
        comparisons,
        result_dir / "paired_comparison.csv"
    )

    return comparisons


# ==========================================
# 8. Common plotting function
# ==========================================

def plot_metric(
    summary,
    metric,
    label,
    color
):

    means = np.array([
        row[f"{metric}_mean"]
        for row in summary
    ])

    lower = np.array([
        row[f"{metric}_lower"]
        for row in summary
    ])

    upper = np.array([
        row[f"{metric}_upper"]
        for row in summary
    ])

    plt.plot(
        CORRELATIONS,
        means,
        "o-",
        color=color,
        linewidth=2,
        markersize=7,
        label=label
    )

    plt.fill_between(
        CORRELATIONS,
        lower,
        upper,
        color=color,
        alpha=0.15
    )


def format_plot(title, ylabel, filename):

    plt.xticks(
        CORRELATIONS,
        [str(rho) for rho in CORRELATIONS]
    )

    plt.xlabel(r"Feature correlation $\rho$")

    plt.ylabel(ylabel)

    plt.title(title)

    plt.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        plot_dir / filename,
        dpi=300
    )

    plt.close()


# ==========================================
# 9. Graph 1 - Correlation vs memorization
# ==========================================

def plot_memorization_time(summary):

    plt.figure(figsize=(8, 5))

    plot_metric(
        summary,
        "t1",
        r"Memorization time $t_1$",
        "blue"
    )

    format_plot(
        "Effect of feature correlation on memorization",
        "Training steps",
        "correlation_t1.png"
    )


# ==========================================
# 10. Graph 2 - Correlation vs generalization
# ==========================================

def plot_generalization_time(summary):

    plt.figure(figsize=(8, 5))

    plot_metric(
        summary,
        "t2_population",
        "Population generalization time",
        "red"
    )

    plot_metric(
        summary,
        "t2_test",
        "Test generalization time",
        "blue"
    )

    format_plot(
        "Effect of feature correlation on generalization",
        "Training steps",
        "correlation_t2.png"
    )


# ==========================================
# 11. Graph 3 - Correlation vs grokking delay
# ==========================================

def plot_grokking_delay(summary):

    plt.figure(figsize=(8, 5))

    plot_metric(
        summary,
        "delay_population",
        "Population grokking delay",
        "purple"
    )

    plot_metric(
        summary,
        "delay_test",
        "Test grokking delay",
        "green"
    )

    plt.axhline(
        y=0,
        color="black",
        linestyle="--",
        alpha=0.5
    )

    format_plot(
        "Effect of feature correlation on grokking delay",
        r"Grokking delay $t_2-t_1$",
        "correlation_delay.png"
    )


# ==========================================
# 12. Graph 4 - Training and population losses
# ==========================================

def plot_loss_curves():

    plt.figure(figsize=(10, 6))

    for rho, color in zip(
        CORRELATIONS,
        COLORS
    ):

        with np.load(
            result_dir / f"loss_rho_{rho}.npz"
        ) as data:

            train_loss = data["train_loss"]

            population_loss = data[
                "population_loss"
            ]

        steps = np.arange(len(train_loss))

        # Dashed lines represent training loss
        plt.plot(
            steps[1:],
            train_loss[1:],
            linestyle="--",
            color=color,
            linewidth=2,
            label=rf"Train $\rho={rho}$"
        )

        # Solid lines represent population loss
        plt.plot(
            steps[1:],
            population_loss[1:],
            linestyle="-",
            color=color,
            linewidth=2,
            label=rf"Population $\rho={rho}$"
        )

    # Threshold line
    plt.axhline(
        y=EPSILON,
        color="black",
        linestyle=":",
        linewidth=2,
        label=rf"Threshold $\epsilon={EPSILON}$"
    )

    plt.xscale("log")

    plt.yscale("log")

    plt.xlabel("Training steps")

    plt.ylabel("Mean squared error")

    plt.title(
        "Grokking under different feature correlations"
    )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    plt.legend(fontsize=9, ncol=2)

    plt.tight_layout()

    plt.savefig(
        plot_dir / "correlation_loss_curves.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 13. Main execution
# ==========================================

if __name__ == "__main__":

    print(
        "Starting feature correlation experiment"
    )

    results = run_experiment()

    print(
        "\\nCalculating bootstrap confidence intervals..."
    )

    summary = calculate_statistics(results)

    comparisons = paired_comparison(results)

    print("\nGenerating graphs...")

    plot_memorization_time(summary)

    plot_generalization_time(summary)

    plot_grokking_delay(summary)

    plot_loss_curves()

    print("\nFinal results")

    for row in summary:

        print(

            f"Rho = {row['rho']} | "

            f"Mean t1 = {row['t1_mean']:.2f} | "

            f"Mean population t2 = "
            f"{row['t2_population_mean']:.2f} | "

            f"Mean isotropic t2 = "
            f"{row['t2_isotropic_mean']:.2f} | "

            f"Mean delay = "
            f"{row['delay_population_mean']:.2f}"

        )

    print("\nExperiment completed successfully!")