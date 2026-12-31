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
    M,
    N_TRIALS,
    WEIGHT_DECAY,
    STEP_SIZE,
    EPSILON,
    MAX_STEPS,
    PLOTS_DIR,
    RESULTS_DIR,
    generate_teacher,
    generate_linear_data,
    initialize_weights,
    population_error,
    grokking_delay,
    bootstrap_ci,
    paired_bootstrap_ci,
    get_trial_seeds
)


# ==========================================
# 1. Experimental configuration
# ==========================================

TEST_SIZES = [100, 500, 1000, 2000, 5000, 10000]

BASELINE_TEST_SIZE = 2000

MAX_TEST_SIZE = max(TEST_SIZES)


# ==========================================
# 2. Create output directories
# ==========================================

plot_dir = PLOTS_DIR / "test_set_size"

result_dir = RESULTS_DIR / "test_set_size"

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
# 4. Train and track multiple test sizes
# ==========================================

def train_multiple_test_sizes(
    X_train,
    y_train,
    X_test,
    y_test,
    theta_star,
    init_seed
):

    n, m = X_train.shape

    # Initialize student weights
    w = initialize_weights(
        m,
        seed=init_seed
    )

    # Memorization time
    t1 = None

    # Exact population generalization time
    t2_population = None

    # Generalization time for each test size
    t2_test = {
        size: None
        for size in TEST_SIZES
    }

    # Gradient descent loop
    for t in range(MAX_STEPS + 1):

        # Calculate training loss
        train_residual = X_train @ w - y_train

        train_loss = np.mean(
            train_residual ** 2
        )

        # Calculate exact population loss
        pop_loss = population_error(
            w,
            theta_star
        )

        # Calculate test predictions
        test_residual = X_test @ w - y_test

        squared_errors = test_residual ** 2

        # Calculate cumulative squared errors
        cumulative_errors = np.cumsum(
            squared_errors
        )

        # Check memorization
        if t1 is None and train_loss <= EPSILON:

            t1 = t

            print(
                f"Memorization time t1 = {t1}"
            )

        # Check exact population generalization
        if (
            t2_population is None
            and pop_loss <= EPSILON
        ):

            t2_population = t

            print(
                f"Population t2 = {t2_population}"
            )

        # Check each test set size
        for size in TEST_SIZES:

            test_loss = (
                cumulative_errors[size - 1] / size
            )

            if (
                t2_test[size] is None
                and test_loss <= EPSILON
            ):

                t2_test[size] = t

                print(
                    f"Test size = {size} | "
                    f"t2 = {t}"
                )

        # Check whether all thresholds are reached
        completed = (

            t1 is not None

            and t2_population is not None

            and all(
                value is not None
                for value in t2_test.values()
            )
        )

        if completed or t == MAX_STEPS:
            break

        # Gradient descent update
        grad = (

            X_train.T @ train_residual

        ) / n + WEIGHT_DECAY * w

        w = w - STEP_SIZE * grad

    return t1, t2_population, t2_test


# ==========================================
# 5. Run experiment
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

        # Generate teacher weights
        theta_star = generate_teacher(
            m=M,
            seed=seeds["teacher"]
        )

        # Generate training data
        X_train, y_train = generate_linear_data(
            n=N_TRAIN,
            m=M,
            theta_star=theta_star,
            seed=seeds["train"]
        )

        # Generate maximum test dataset
        X_test, y_test = generate_linear_data(
            n=MAX_TEST_SIZE,
            m=M,
            theta_star=theta_star,
            seed=seeds["test"]
        )

        # Train once per trial
        t1, t2_population, t2_test = (
            train_multiple_test_sizes(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                theta_star=theta_star,
                init_seed=seeds["initialization"]
            )
        )

        # Extract results
        for size in TEST_SIZES:

            measured_t2 = t2_test[size]

            # Calculate grokking delays
            delay_test = grokking_delay(
                t1,
                measured_t2
            )

            delay_population = grokking_delay(
                t1,
                t2_population
            )

            # Calculate timing errors
            if (
                measured_t2 is not None
                and t2_population is not None
            ):

                timing_error = (
                    measured_t2 - t2_population
                )

                absolute_error = abs(timing_error)

            else:

                timing_error = np.nan
                absolute_error = np.nan

            results.append({

                "trial": trial + 1,

                "test_size": size,

                "t1": t1,

                "t2_test": measured_t2,

                "t2_population": t2_population,

                "delay_test": delay_test,

                "delay_population": delay_population,

                "timing_error": timing_error,

                "absolute_error": absolute_error

            })

        # Save progress after every trial
        save_csv(
            results,
            result_dir / "test_size_results.csv"
        )

    return results


# ==========================================
# 6. Extract values
# ==========================================

def extract_values(results, size, metric):

    return np.array([

        row[metric]

        for row in results

        if row["test_size"] == size

    ], dtype=float)


# ==========================================
# 7. Bootstrap for standard deviation
# ==========================================

def bootstrap_std_ci(
    values,
    n_bootstrap=10000,
    seed=42
):

    values = np.asarray(values, dtype=float)

    if not np.all(np.isfinite(values)):

        raise ValueError(
            "Some trials did not reach the threshold"
        )

    rng = np.random.default_rng(seed)

    samples = rng.choice(
        values,
        size=(n_bootstrap, len(values)),
        replace=True
    )

    bootstrap_stds = np.std(
        samples,
        axis=1,
        ddof=1
    )

    lower = np.quantile(
        bootstrap_stds,
        0.025
    )

    upper = np.quantile(
        bootstrap_stds,
        0.975
    )

    return np.std(values, ddof=1), lower, upper


# ==========================================
# 8. Calculate statistics
# ==========================================

def calculate_statistics(results):

    summary = []

    metrics = [
        "t1",
        "t2_test",
        "t2_population",
        "delay_test",
        "delay_population",
        "timing_error",
        "absolute_error"
    ]

    for size in TEST_SIZES:

        row = {
            "test_size": size
        }

        for metric in metrics:

            values = extract_values(
                results,
                size,
                metric
            )

            mean, lower, upper = bootstrap_ci(
                values
            )

            row[f"{metric}_mean"] = mean

            row[f"{metric}_lower"] = lower

            row[f"{metric}_upper"] = upper

        # Standard deviation of signed timing error
        errors = extract_values(
            results,
            size,
            "timing_error"
        )

        std, lower, upper = bootstrap_std_ci(
            errors
        )

        row["timing_std"] = std

        row["timing_std_lower"] = lower

        row["timing_std_upper"] = upper

        summary.append(row)

    save_csv(
        summary,
        result_dir / "test_size_summary.csv"
    )

    return summary


# ==========================================
# 9. Paired bootstrap comparison
# ==========================================

def paired_comparison(results):

    comparisons = []

    baseline = extract_values(
        results,
        BASELINE_TEST_SIZE,
        "absolute_error"
    )

    for size in TEST_SIZES:

        if size == BASELINE_TEST_SIZE:
            continue

        current = extract_values(
            results,
            size,
            "absolute_error"
        )

        mean, lower, upper = paired_bootstrap_ci(
            current,
            baseline
        )

        comparisons.append({

            "test_size": size,

            "baseline": BASELINE_TEST_SIZE,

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
# 10. Common plotting function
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
        TEST_SIZES,
        means,
        "o-",
        color=color,
        linewidth=2,
        label=label
    )

    plt.fill_between(
        TEST_SIZES,
        lower,
        upper,
        color=color,
        alpha=0.15
    )


def format_plot(title, ylabel, filename):

    plt.xscale("log")

    plt.xticks(
        TEST_SIZES,
        [str(size) for size in TEST_SIZES],
        rotation=20
    )

    plt.xlabel("Test set size")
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
# 11. Graph 1 - Generalization time
# ==========================================

def plot_generalization_time(summary):

    plt.figure(figsize=(8, 5))

    plot_metric(
        summary,
        "t2_test",
        "Empirical generalization time",
        "blue"
    )

    population_mean = summary[0][
        "t2_population_mean"
    ]

    plt.axhline(
        y=population_mean,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Mean population generalization time"
    )

    format_plot(
        "Effect of test set size on generalization time",
        "Generalization time (training steps)",
        "test_size_t2.png"
    )


# ==========================================
# 12. Graph 2 - Absolute timing error
# ==========================================

def plot_absolute_error(summary):

    plt.figure(figsize=(8, 5))

    plot_metric(
        summary,
        "absolute_error",
        "Mean absolute timing error",
        "purple"
    )

    format_plot(
        "Test set size vs absolute timing error",
        "Absolute timing error (steps)",
        "test_size_absolute_error.png"
    )


# ==========================================
# 13. Graph 3 - Grokking delay
# ==========================================

def plot_grokking_delay(summary):

    plt.figure(figsize=(8, 5))

    plot_metric(
        summary,
        "delay_test",
        "Empirical grokking delay",
        "blue"
    )

    population_delay = summary[0][
        "delay_population_mean"
    ]

    plt.axhline(
        y=population_delay,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Mean population grokking delay"
    )

    format_plot(
        "Effect of test set size on grokking delay",
        "Grokking delay (steps)",
        "test_size_delay.png"
    )


# ==========================================
# 14. Graph 4 - Timing variability
# ==========================================

def plot_timing_variability(summary):

    plt.figure(figsize=(8, 5))

    std = np.array([
        row["timing_std"]
        for row in summary
    ])

    lower = np.array([
        row["timing_std_lower"]
        for row in summary
    ])

    upper = np.array([
        row["timing_std_upper"]
        for row in summary
    ])

    plt.plot(
        TEST_SIZES,
        std,
        "o-",
        color="green",
        linewidth=2,
        label="Standard deviation of timing error"
    )

    plt.fill_between(
        TEST_SIZES,
        lower,
        upper,
        color="green",
        alpha=0.15
    )

    format_plot(
        "Effect of test set size on timing variability",
        "Standard deviation (steps)",
        "test_size_variability.png"
    )


# ==========================================
# 15. Main execution
# ==========================================

if __name__ == "__main__":

    print("Starting test set size experiment")

    results = run_experiment()

    print("\nCalculating statistical results...")

    summary = calculate_statistics(results)

    comparisons = paired_comparison(results)

    print("\nGenerating graphs...")

    plot_generalization_time(summary)

    plot_absolute_error(summary)

    plot_grokking_delay(summary)

    plot_timing_variability(summary)

    print("\nFinal results")

    for row in summary:

        print(

            f"Test size = {row['test_size']} | "

            f"Mean t2 = {row['t2_test_mean']:.2f} | "

            f"Population t2 = "
            f"{row['t2_population_mean']:.2f} | "

            f"MAE = {row['absolute_error_mean']:.2f} | "

            f"STD = {row['timing_std']:.2f}"

        )

    print("\nExperiment completed successfully!")