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

THRESHOLDS = [0.005, 0.01, 0.02, 0.05]

BASELINE_THRESHOLD = 0.01


# ==========================================
# 2. Create output directories
# ==========================================

plot_dir = PLOTS_DIR / "threshold"
result_dir = RESULTS_DIR / "threshold"

plot_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. Run threshold experiment
# ==========================================

def run_experiment():

    results = []

    for trial in range(N_TRIALS):

        print("\n" + "=" * 50)
        print(f"Running trial {trial + 1}/{N_TRIALS}")
        print("=" * 50)

        # Generate reproducible seeds
        seeds = get_trial_seeds(trial)

        # Generate teacher weights
        theta_star = generate_teacher(
            m=M,
            seed=seeds["teacher"]
        )

        # Generate training dataset
        X_train, y_train = generate_linear_data(
            n=N_TRAIN,
            m=M,
            theta_star=theta_star,
            seed=seeds["train"]
        )

        # Generate test dataset
        X_test, y_test = generate_linear_data(
            n=N_TEST,
            m=M,
            theta_star=theta_star,
            seed=seeds["test"]
        )

        # Train once for all four thresholds
        w, history, timings = ridge_gd_with_tracking(
            X_train=X_train,
            y_train=y_train,
            theta_star=theta_star,
            X_test=X_test,
            y_test=y_test,
            init_seed=seeds["initialization"],
            thresholds=THRESHOLDS,
            verbose=False
        )

        # Save first trial for loss visualization
        if trial == 0:

            np.savez(
                result_dir / "loss_history.npz",
                train_loss=history["train_loss"],
                test_loss=history["test_loss"],
                population_loss=history["population_loss"]
            )

        # Extract results for every threshold
        for eps in THRESHOLDS:

            t1 = timings[eps]["t1"]
            t2_test = timings[eps]["t2_test"]
            t2_population = timings[eps]["t2_population"]

            delay_test = grokking_delay(
                t1,
                t2_test
            )

            delay_population = grokking_delay(
                t1,
                t2_population
            )

            results.append({
                "trial": trial + 1,
                "threshold": eps,
                "t1": t1,
                "t2_test": t2_test,
                "t2_population": t2_population,
                "delay_test": delay_test,
                "delay_population": delay_population
            })

            print(
                f"Threshold = {eps} | "
                f"t1 = {t1} | "
                f"t2 = {t2_test} | "
                f"Delay = {delay_test}"
            )

        # Save progress after every trial
        save_csv(
            results,
            result_dir / "threshold_results.csv"
        )

    return results


# ==========================================
# 4. Save results to CSV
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
# 5. Extract values for each threshold
# ==========================================

def extract_values(results, eps, metric):

    return np.array([

        row[metric]

        for row in results

        if row["threshold"] == eps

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
        "delay_test",
        "delay_population"
    ]

    for eps in THRESHOLDS:

        row = {"threshold": eps}

        for metric in metrics:

            values = extract_values(
                results,
                eps,
                metric
            )

            mean, lower, upper = bootstrap_ci(values)

            row[f"{metric}_mean"] = mean
            row[f"{metric}_lower"] = lower
            row[f"{metric}_upper"] = upper

        summary.append(row)

    save_csv(
        summary,
        result_dir / "threshold_summary.csv"
    )

    return summary


# ==========================================
# 7. Paired bootstrap comparison
# ==========================================

def paired_comparison(results):

    comparisons = []

    baseline = extract_values(
        results,
        BASELINE_THRESHOLD,
        "delay_test"
    )

    for eps in THRESHOLDS:

        if eps == BASELINE_THRESHOLD:
            continue

        current = extract_values(
            results,
            eps,
            "delay_test"
        )

        mean, lower, upper = paired_bootstrap_ci(
            current,
            baseline
        )

        comparisons.append({
            "threshold": eps,
            "baseline": BASELINE_THRESHOLD,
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
# 8. Graph 1 - Threshold vs t1 and t2
# ==========================================

def plot_crossing_times(summary):

    plt.figure(figsize=(8, 5))

    for metric, label, color in [
        ("t1", r"$t_1$ Memorization", "blue"),
        ("t2_test", r"$t_2$ Generalization", "red")
    ]:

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

        plt.errorbar(
            THRESHOLDS,
            means,
            yerr=[means - lower, upper - means],
            fmt="o-",
            color=color,
            capsize=5,
            linewidth=2,
            label=label
        )

    plt.xscale("log")
    plt.yscale("log")

    plt.xticks(
        THRESHOLDS,
        [str(eps) for eps in THRESHOLDS]
    )

    plt.xlabel(r"Threshold $\epsilon$")
    plt.ylabel("Training steps")

    plt.title("Effect of threshold on memorization and generalization")

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        plot_dir / "threshold_t1_t2.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 9. Graph 2 - Threshold vs grokking delay
# ==========================================

def plot_grokking_delay(summary):

    plt.figure(figsize=(8, 5))

    for metric, label, color in [
        ("delay_test", "Test-based delay", "purple"),
        ("delay_population", "Population-based delay", "green")
    ]:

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

        plt.errorbar(
            THRESHOLDS,
            means,
            yerr=[means - lower, upper - means],
            fmt="o-",
            color=color,
            capsize=5,
            linewidth=2,
            label=label
        )

    plt.xscale("log")

    plt.xticks(
        THRESHOLDS,
        [str(eps) for eps in THRESHOLDS]
    )

    plt.xlabel(r"Threshold $\epsilon$")
    plt.ylabel(r"Grokking delay $t_2-t_1$")

    plt.title("Effect of threshold on grokking delay")

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        plot_dir / "threshold_delay.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 10. Graph 3 - Loss curves with thresholds
# ==========================================

def plot_loss_curves():

    data = np.load(
        result_dir / "loss_history.npz"
    )

    train_loss = data["train_loss"]
    test_loss = data["test_loss"]

    steps = np.arange(len(train_loss))

    plt.figure(figsize=(10, 6))

    plt.plot(
        steps[1:],
        train_loss[1:],
        color="blue",
        linewidth=2,
        label="Training loss"
    )

    plt.plot(
        steps[1:],
        test_loss[1:],
        color="red",
        linewidth=2,
        label="Test loss"
    )

    colors = [
        "green",
        "purple",
        "orange",
        "black"
    ]

    for eps, color in zip(THRESHOLDS, colors):

        plt.axhline(
            y=eps,
            color=color,
            linestyle="--",
            label=rf"$\epsilon={eps}$"
        )

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("Training steps")
    plt.ylabel("Mean squared error")

    plt.title("Grokking under different error thresholds")

    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        plot_dir / "threshold_loss_curves.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 11. Main execution
# ==========================================

if __name__ == "__main__":

    print("Starting threshold ablation experiment")

    results = run_experiment()

    print("\nCalculating bootstrap confidence intervals...")

    summary = calculate_statistics(results)

    comparisons = paired_comparison(results)

    print("\nGenerating plots...")

    plot_crossing_times(summary)

    plot_grokking_delay(summary)

    plot_loss_curves()

    print("\nFinal results")

    for row in summary:

        print(
            f"Threshold = {row['threshold']} | "
            f"Mean t1 = {row['t1_mean']:.2f} | "
            f"Mean t2 = {row['t2_test_mean']:.2f} | "
            f"Mean delay = {row['delay_test_mean']:.2f}"
        )

    print("\nExperiment completed successfully!")