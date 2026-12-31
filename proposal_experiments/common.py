import numpy as np
from pathlib import Path


# ==========================================
# 1. Default experimental configuration
# ==========================================

N_TRAIN = 100
N_TEST = 2000
M = 1000

WEIGHT_DECAY = 1e-4
STEP_SIZE = 1.0
EPSILON = 0.01
INIT_VARIANCE = 1.0

N_TRIALS = 20
MAX_STEPS = 100000
N_BOOTSTRAP = 10000


# ==========================================
# 2. Directory setup
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PLOTS_DIR = BASE_DIR / "plots"
RESULTS_DIR = BASE_DIR / "results"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. Generate teacher weights
# ==========================================

def generate_teacher(m, seed=0, alignment="random"):

    rng = np.random.default_rng(seed)

    # Dominant correlation direction
    u = np.ones(m) / np.sqrt(m)

    if alignment == "random":

        theta_star = rng.normal(0.0, 1.0, size=m)

    elif alignment == "parallel":

        theta_star = u.copy()

    elif alignment == "orthogonal":

        theta_star = rng.normal(0.0, 1.0, size=m)

        theta_star = theta_star - np.dot(theta_star, u) * u

    else:
        raise ValueError("Invalid teacher alignment")

    # Normalize teacher weights
    norm = np.linalg.norm(theta_star)

    if norm == 0:
        raise ValueError("Teacher norm cannot be zero")

    theta_star = theta_star / norm

    return theta_star


# ==========================================
# 4. Generate synthetic linear data
# ==========================================

def generate_linear_data(
    n,
    m,
    theta_star,
    seed=0,
    rho=0.0
):

    if not 0 <= rho < 1:
        raise ValueError("rho must be between 0 and 1")

    rng = np.random.default_rng(seed)

    if rho == 0:

        # Original author's data generation
        X = rng.normal(
            0.0,
            1.0 / np.sqrt(m),
            size=(n, m)
        )

    else:

        # Independent Gaussian features
        Z = rng.normal(
            0.0,
            1.0,
            size=(n, m)
        )

        # Shared Gaussian component
        shared = rng.normal(
            0.0,
            1.0,
            size=(n, 1)
        )

        # Generate equicorrelated features
        X = (
            np.sqrt(1 - rho) * Z
            + np.sqrt(rho) * shared
        ) / np.sqrt(m)

    # Generate labels
    y = X @ theta_star

    return X, y


# ==========================================
# 5. Initialize student weights
# ==========================================

def initialize_weights(
    m,
    init_variance=INIT_VARIANCE,
    seed=100
):

    if init_variance < 0:
        raise ValueError("Variance cannot be negative")

    rng = np.random.default_rng(seed)

    w = rng.normal(
        loc=0.0,
        scale=np.sqrt(init_variance),
        size=m
    )

    return w


# ==========================================
# 6. Calculate mean squared error
# ==========================================

def calculate_mse(X, y, w):

    residual = X @ w - y

    return np.mean(residual ** 2)


# ==========================================
# 7. Calculate exact population error
# ==========================================

def population_error(w, theta_star, rho=0.0):

    difference = w - theta_star

    m = len(w)

    isotropic_term = (
        (1 - rho) * np.dot(difference, difference)
    )

    correlation_term = (
        rho * np.sum(difference) ** 2
    )

    return (isotropic_term + correlation_term) / m


# ==========================================
# 8. Ridge regression gradient descent
# ==========================================

def ridge_gd_with_tracking(
    X_train,
    y_train,
    theta_star,
    X_test=None,
    y_test=None,
    weight_decay=WEIGHT_DECAY,
    step_size=STEP_SIZE,
    max_steps=MAX_STEPS,
    init_variance=INIT_VARIANCE,
    init_seed=100,
    rho=0.0,
    thresholds=None,
    verbose=False
):

    n, m = X_train.shape

    if thresholds is None:
        thresholds = [EPSILON]

    if (X_test is None) != (y_test is None):
        raise ValueError("Provide both X_test and y_test")

    # Initialize student weights
    w = initialize_weights(
        m,
        init_variance=init_variance,
        seed=init_seed
    )

    # Store loss histories
    history = {
        "train_loss": [],
        "test_loss": [],
        "population_loss": [],
        "isotropic_loss": []
    }

    # Store threshold crossing times
    timings = {}

    for eps in thresholds:

        timings[eps] = {
            "t1": None,
            "t2_test": None,
            "t2_population": None,
            "t2_isotropic": None
        }

    # Gradient descent loop
    for t in range(max_steps + 1):

        # Training loss
        train_residual = X_train @ w - y_train

        train_loss = np.mean(train_residual ** 2)

        # Exact population loss
        pop_loss = population_error(
            w,
            theta_star,
            rho=rho
        )

        # Common isotropic evaluation loss
        iso_loss = population_error(
            w,
            theta_star,
            rho=0.0
        )

        # Finite test set loss
        test_loss = None

        if X_test is not None:

            test_loss = calculate_mse(
                X_test,
                y_test,
                w
            )

        # Save loss histories
        history["train_loss"].append(train_loss)
        history["population_loss"].append(pop_loss)
        history["isotropic_loss"].append(iso_loss)

        if test_loss is not None:
            history["test_loss"].append(test_loss)

        # Track crossing times for every threshold
        for eps in thresholds:

            record = timings[eps]

            if record["t1"] is None and train_loss <= eps:

                record["t1"] = t

            if (
                record["t2_population"] is None
                and pop_loss <= eps
            ):

                record["t2_population"] = t

            if (
                record["t2_isotropic"] is None
                and iso_loss <= eps
            ):

                record["t2_isotropic"] = t

            if (
                test_loss is not None
                and record["t2_test"] is None
                and test_loss <= eps
            ):

                record["t2_test"] = t

        # Print training progress
        if verbose and t % 5000 == 0:

            print(
                f"Step {t}: "
                f"Train loss = {train_loss:.6f}, "
                f"Population loss = {pop_loss:.6f}"
            )

        # Check whether all thresholds are reached
        completed = all(

            record["t1"] is not None
            and record["t2_population"] is not None
            and record["t2_isotropic"] is not None
            and (
                X_test is None
                or record["t2_test"] is not None
            )

            for record in timings.values()
        )

        if completed or t == max_steps:
            break

        # Gradient of ridge regression objective
        grad = (
            X_train.T @ train_residual
        ) / n + weight_decay * w

        # Gradient descent update
        w = w - step_size * grad

    # Convert histories into NumPy arrays
    for key in history:

        history[key] = np.array(history[key])

    return w, history, timings


# ==========================================
# 9. Calculate grokking delay
# ==========================================

def grokking_delay(t1, t2):

    if t1 is None or t2 is None:
        return np.nan

    return t2 - t1


# ==========================================
# 10. Bootstrap confidence interval
# ==========================================

def bootstrap_ci(
    values,
    n_bootstrap=N_BOOTSTRAP,
    confidence=0.95,
    seed=42
):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        raise ValueError("No observations provided")

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Some trials did not reach the threshold"
        )

    rng = np.random.default_rng(seed)

    bootstrap_samples = rng.choice(
        values,
        size=(n_bootstrap, len(values)),
        replace=True
    )

    bootstrap_means = np.mean(
        bootstrap_samples,
        axis=1
    )

    alpha = (1 - confidence) / 2

    lower = np.quantile(
        bootstrap_means,
        alpha
    )

    upper = np.quantile(
        bootstrap_means,
        1 - alpha
    )

    return np.mean(values), lower, upper


# ==========================================
# 11. Paired bootstrap comparison
# ==========================================

def paired_bootstrap_ci(
    values_a,
    values_b,
    n_bootstrap=N_BOOTSTRAP,
    confidence=0.95,
    seed=42
):

    values_a = np.asarray(values_a, dtype=float)
    values_b = np.asarray(values_b, dtype=float)

    if values_a.shape != values_b.shape:
        raise ValueError("Paired trials must have equal shapes")

    differences = values_a - values_b

    return bootstrap_ci(
        differences,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed
    )


# ==========================================
# 12. Generate reproducible trial seeds
# ==========================================

def get_trial_seeds(trial):

    return {
        "teacher": trial * 1000,
        "train": trial * 1000 + 1,
        "test": trial * 1000 + 2,
        "initialization": trial * 1000 + 100
    }