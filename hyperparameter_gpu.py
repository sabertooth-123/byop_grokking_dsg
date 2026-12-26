import numpy as np
import torch
import copy
import math
import argparse
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm

from neural_networks import OhlReLU
from regression import data_generation
from training_conf import training_conf_rf
from helper_functions import last_nonzero_value_and_index


# ============================================================
# GPU CONFIGURATION
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

DATA_DIR = Path("optimization_data/hyperparameter_gpu")
PLOT_DIR = Path("plots/hyperparameter_gpu")

DATA_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# COMMON TRAINING FUNCTION
# ============================================================

def fit_output(
    model,
    optimizer,
    loss_func,
    data,
    n_iters,
    threshold
):
    """
    Train the output layer of a random features network.
    """

    model_device = next(model.parameters()).device

    x_train, y_train, x_test, y_test = (
        tensor.to(model_device) for tensor in data
    )

    # Precompute frozen hidden layer features
    with torch.no_grad():

        train_features = model.activation(
            model.hidden(x_train)
        )

        test_features = model.activation(
            model.hidden(x_test)
        )

    losses = np.zeros(n_iters)
    losses_test = np.zeros(n_iters)

    t1 = None
    t2 = None

    for it in tqdm(range(n_iters)):

        # Training prediction
        prediction = model.predict(train_features)

        # Training loss
        loss = loss_func(prediction, y_train)

        # Test prediction and loss
        with torch.no_grad():

            prediction_test = model.predict(test_features)

            loss_test = loss_func(
                prediction_test,
                y_test
            )

            train_value, test_value = torch.stack(
                (loss.detach(), loss_test)
            ).tolist()

        # Check numerical stability
        if not (
            math.isfinite(train_value)
            and math.isfinite(test_value)
        ):
            raise FloatingPointError(
                f"Nonfinite loss at iteration {it}"
            )

        losses[it] = train_value
        losses_test[it] = test_value

        # Initial losses
        if it == 0:

            tqdm.write(
                f"Initial train loss: {train_value}"
            )

            tqdm.write(
                f"Initial test loss: {test_value}"
            )

        # Memorization
        if train_value <= threshold and t1 is None:

            t1 = it

            tqdm.write(
                f"Reach overfitting with test loss "
                f"{test_value}"
            )

            tqdm.write(
                f"Memorization time t1 = {t1}"
            )

        # Generalization
        if test_value <= threshold:

            t2 = it

            tqdm.write(
                "Reach good generalization"
            )

            tqdm.write(
                f"Generalization time t2 = {t2}"
            )

            break

        # Gradient descent
        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        optimizer.step()

    print(f"t1 = {t1}")
    print(f"t2 = {t2}")

    if t1 is not None and t2 is not None:

        print(f"Grokking delay = {t2 - t1}")

    return losses, losses_test


# ============================================================
# EXPERIMENT 1: WEIGHT DECAY
# ============================================================

def training_regularization(training_conf):

    """
    Training a student network by gradient descent
    with regularization tuning.
    """

    d_input = training_conf['d_input']
    n_train = training_conf['n_train']
    n_test = training_conf['n_test']
    m_teacher = training_conf['m_teacher']
    zero_teacher = training_conf['zero_teacher']
    m_student = training_conf['m_student']
    n_iters = training_conf['n_iters']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    threshold = training_conf['threshold']

    n_rounds = 1

    lambda_choices = [1e-4, 1e-5, 1e-6]

    losses_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    losses_test_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    init_hidden_scale = 1 / math.sqrt(
        d_input * m_student
    )

    init_output_scale = 1

    student = OhlReLU(
        d_input=d_input,
        m_hidden=m_student,
        d_output=1,
        init_hidden_scale=init_hidden_scale,
        init_output_scale=init_output_scale,
        bias_hidden=False,
        bias_output=False,
        single_neuron=False,
        ntk_init=ntk_init
    )

    for lambda_id in range(3):

        lambda_choice = lambda_choices[lambda_id]

        print("\n" + "=" * 50)
        print(f"Weight decay = {lambda_choice}")
        print("=" * 50)

        student_copy = copy.deepcopy(student).to(device)

        # Freeze hidden layer
        for param in student_copy.hidden.parameters():

            param.requires_grad = False

        loss_func = torch.nn.MSELoss(
            reduction='mean'
        )

        optimizer = torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                student_copy.parameters()
            ),
            lr=step_size,
            weight_decay=lambda_choice
        )

        for n_round in range(n_rounds):

            x_train, y_train, x_test, y_test = (
                data_generation(
                    d_input,
                    n_train,
                    n_test,
                    m_teacher,
                    zero_teacher=zero_teacher
                )
            )

            losses, losses_test = fit_output(
                student_copy,
                optimizer,
                loss_func,
                (x_train, y_train, x_test, y_test),
                n_iters,
                threshold
            )

            losses_matrix[
                lambda_id, n_round, :
            ] = losses

            losses_test_matrix[
                lambda_id, n_round, :
            ] = losses_test

    np.save(
        DATA_DIR / "losses.npy",
        losses_matrix
    )

    np.save(
        DATA_DIR / "losses_test.npy",
        losses_test_matrix
    )


# ============================================================
# EXPERIMENT 2: SAMPLE SIZE
# ============================================================

def training_sample_size(training_conf):

    """
    Training a student network by gradient descent
    with sample size tuning.
    """

    d_input = training_conf['d_input']
    n_test = training_conf['n_test']
    m_teacher = training_conf['m_teacher']
    zero_teacher = training_conf['zero_teacher']
    m_student = training_conf['m_student']
    weight_decay = training_conf['weight_decay']
    n_iters = training_conf['n_iters']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    threshold = training_conf['threshold']

    n_rounds = 1

    n_train_choices = [100, 200, 500]

    losses_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    losses_test_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    init_hidden_scale = 1 / math.sqrt(
        d_input * m_student
    )

    init_output_scale = 1

    student = OhlReLU(
        d_input=d_input,
        m_hidden=m_student,
        d_output=1,
        init_hidden_scale=init_hidden_scale,
        init_output_scale=init_output_scale,
        bias_hidden=False,
        bias_output=False,
        single_neuron=False,
        ntk_init=ntk_init
    )

    for n_train_id in range(3):

        n_train = n_train_choices[n_train_id]

        print("\n" + "=" * 50)
        print(f"Training sample size = {n_train}")
        print("=" * 50)

        student_copy = copy.deepcopy(student).to(device)

        # Freeze hidden layer
        for param in student_copy.hidden.parameters():

            param.requires_grad = False

        loss_func = torch.nn.MSELoss(
            reduction='mean'
        )

        optimizer = torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                student_copy.parameters()
            ),
            lr=step_size,
            weight_decay=weight_decay
        )

        for n_round in range(n_rounds):

            x_train, y_train, x_test, y_test = (
                data_generation(
                    d_input,
                    n_train,
                    n_test,
                    m_teacher,
                    zero_teacher=zero_teacher
                )
            )

            losses, losses_test = fit_output(
                student_copy,
                optimizer,
                loss_func,
                (x_train, y_train, x_test, y_test),
                n_iters,
                threshold
            )

            losses_matrix[
                n_train_id, n_round, :
            ] = losses

            losses_test_matrix[
                n_train_id, n_round, :
            ] = losses_test

    np.save(
        DATA_DIR / "losses_sample_size.npy",
        losses_matrix
    )

    np.save(
        DATA_DIR / "losses_test_sample_size.npy",
        losses_test_matrix
    )


# ============================================================
# EXPERIMENT 3: INITIALIZATION VARIANCE
# ============================================================

def training_initialization(training_conf):

    """
    Training a student network by gradient descent
    with initialization scale tuning.
    """

    d_input = training_conf['d_input']
    n_test = training_conf['n_test']
    n_train = training_conf['n_train']
    m_teacher = training_conf['m_teacher']
    zero_teacher = training_conf['zero_teacher']
    m_student = training_conf['m_student']
    weight_decay = training_conf['weight_decay']
    n_iters = training_conf['n_iters']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    threshold = training_conf['threshold']

    n_rounds = 1

    initialization_scales = [1, 5, 10]

    losses_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    losses_test_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    x_train, y_train, x_test, y_test = (
        data_generation(
            d_input,
            n_train,
            n_test,
            m_teacher,
            zero_teacher=zero_teacher
        )
    )

    for scale_id in range(3):

        initialization_scale = (
            initialization_scales[scale_id]
        )

        print("\n" + "=" * 50)
        print(
            f"Initialization variance = "
            f"{initialization_scale}"
        )
        print("=" * 50)

        init_hidden_scale = 1 / math.sqrt(
            d_input * m_student
        )

        init_output_scale = math.sqrt(
            initialization_scale
        )

        student = OhlReLU(
            d_input=d_input,
            m_hidden=m_student,
            d_output=1,
            init_hidden_scale=init_hidden_scale,
            init_output_scale=init_output_scale,
            bias_hidden=False,
            bias_output=False,
            single_neuron=False,
            ntk_init=ntk_init
        ).to(device)

        # Freeze hidden layer
        for param in student.hidden.parameters():

            param.requires_grad = False

        loss_func = torch.nn.MSELoss(
            reduction='mean'
        )

        optimizer = torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                student.parameters()
            ),
            lr=step_size,
            weight_decay=weight_decay
        )

        for n_round in range(n_rounds):

            losses, losses_test = fit_output(
                student,
                optimizer,
                loss_func,
                (x_train, y_train, x_test, y_test),
                n_iters,
                threshold
            )

            losses_matrix[
                scale_id, n_round, :
            ] = losses

            losses_test_matrix[
                scale_id, n_round, :
            ] = losses_test

    np.save(
        DATA_DIR / "losses_initialization.npy",
        losses_matrix
    )

    np.save(
        DATA_DIR / "losses_test_initialization.npy",
        losses_test_matrix
    )


# ============================================================
# EXPERIMENT 4: NETWORK WIDTH
# ============================================================

def training_width(training_conf):

    """
    Training a student network by gradient descent
    with network width tuning.
    """

    d_input = training_conf['d_input']
    n_test = training_conf['n_test']
    n_train = training_conf['n_train']
    m_teacher = training_conf['m_teacher']
    zero_teacher = training_conf['zero_teacher']
    weight_decay = training_conf['weight_decay']
    n_iters = training_conf['n_iters']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    threshold = training_conf['threshold']

    n_rounds = 1

    width_choices = [1000, 10000, 100000]

    losses_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    losses_test_matrix = np.zeros(
        [3, n_rounds, n_iters]
    )

    x_train, y_train, x_test, y_test = (
        data_generation(
            d_input,
            n_train,
            n_test,
            m_teacher,
            zero_teacher=zero_teacher
        )
    )

    for width_id in range(3):

        width = width_choices[width_id]

        print("\n" + "=" * 50)
        print(f"Network width = {width}")
        print("=" * 50)

        init_hidden_scale = 1 / math.sqrt(
            d_input * width
        )

        init_output_scale = 1

        student = OhlReLU(
            d_input=d_input,
            m_hidden=width,
            d_output=1,
            init_hidden_scale=init_hidden_scale,
            init_output_scale=init_output_scale,
            bias_hidden=False,
            bias_output=False,
            single_neuron=False,
            ntk_init=ntk_init
        ).to(device)

        # Freeze hidden layer
        for param in student.hidden.parameters():

            param.requires_grad = False

        loss_func = torch.nn.MSELoss(
            reduction='mean'
        )

        optimizer = torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                student.parameters()
            ),
            lr=step_size,
            weight_decay=weight_decay
        )

        for n_round in range(n_rounds):

            losses, losses_test = fit_output(
                student,
                optimizer,
                loss_func,
                (x_train, y_train, x_test, y_test),
                n_iters,
                threshold
            )

            losses_matrix[
                width_id, n_round, :
            ] = losses

            losses_test_matrix[
                width_id, n_round, :
            ] = losses_test

    np.save(
        DATA_DIR / "losses_width.npy",
        losses_matrix
    )

    np.save(
        DATA_DIR / "losses_test_width.npy",
        losses_test_matrix
    )


# ============================================================
# PLOTTING FUNCTION
# ============================================================

def plot_curves(training_conf, hyperparameter):

    """
    Plot training and test losses for different
    hyperparameter configurations.
    """

    threshold = training_conf['threshold']

    if hyperparameter == "regularization":

        train_file = "losses.npy"
        test_file = "losses_test.npy"

        labels = [
            r"$\lambda=10^{-4}$",
            r"$\lambda=10^{-5}$",
            r"$\lambda=10^{-6}$"
        ]

        title = r"Tuning $\lambda$"
        ymax = 0.5

    elif hyperparameter == "sample_size":

        train_file = "losses_sample_size.npy"
        test_file = "losses_test_sample_size.npy"

        labels = [
            r"$n=100$",
            r"$n=200$",
            r"$n=500$"
        ]

        title = r"Tuning $n$"
        ymax = 0.35

    elif hyperparameter == "initialization":

        train_file = "losses_initialization.npy"
        test_file = "losses_test_initialization.npy"

        labels = [
            r"$\nu^2=1$",
            r"$\nu^2=5$",
            r"$\nu^2=10$"
        ]

        title = r"Tuning $\nu^2$"
        ymax = 4

    elif hyperparameter == "width":

        train_file = "losses_width.npy"
        test_file = "losses_test_width.npy"

        labels = [
            r"$m=1000$",
            r"$m=10000$",
            r"$m=100000$"
        ]

        title = r"Tuning $m$"
        ymax = 0.5

    else:

        raise ValueError("Invalid hyperparameter")

    # Load saved results
    losses_matrix = np.load(
        DATA_DIR / train_file
    )

    losses_test_matrix = np.load(
        DATA_DIR / test_file
    )

    n_iters = losses_matrix.shape[-1]

    colors = [
        "blue",
        "red",
        "lightsalmon"
    ]

    plt.figure(figsize=(25, 12))

    # Logarithmically spaced training steps
    max_logindex = math.floor(
        math.log10(max(n_iters - 1, 1))
    )

    indices = np.array(
        [10 ** i for i in range(max_logindex + 1)],
        dtype=int
    )

    # Include final measured iteration of each experiment
    last_indices = []

    for i in range(3):

        test_losses = losses_test_matrix[i, 0, :]

        _, last_index = last_nonzero_value_and_index(
            test_losses
        )

        last_indices.append(last_index)

    indices = np.unique(
        np.concatenate([
            indices,
            np.array(last_indices)
        ])
    )

    indices = indices[
        (indices > 0) & (indices < n_iters)
    ]

    for i in range(3):

        train_losses = losses_matrix[i, 0, :]
        test_losses = losses_test_matrix[i, 0, :]

        # Exclude unused zero-padded iterations
        valid_indices = indices[
            indices <= last_indices[i]
        ]

        # Training loss: dashed line
        plt.plot(
            np.log10(valid_indices),
            train_losses[valid_indices],
            lw=8,
            color=colors[i],
            linestyle="--",
            label=labels[i]
        )

        # Test loss: solid line
        plt.plot(
            np.log10(valid_indices),
            test_losses[valid_indices],
            lw=8,
            color=colors[i],
            linestyle="-",
            label=labels[i]
        )

    plt.ylim(
        ymin=threshold,
        ymax=ymax
    )

    plt.yticks(fontsize=60)

    plt.ylabel(
        "square loss",
        fontsize=60
    )

    x_labels = [
        rf"$10^{{{i}}}$"
        for i in range(max_logindex + 2)
    ]

    plt.xticks(
        list(range(max_logindex + 2)),
        x_labels,
        fontsize=60
    )

    plt.xlabel(
        "training steps",
        fontsize=60
    )

    plt.title(
        title,
        fontsize=60
    )

    plt.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=5,
        alpha=0.8
    )

    plt.legend(fontsize=50)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{hyperparameter}.png"
    )

    plt.close()

    print(
        f"Graph saved at "
        f"{PLOT_DIR / (hyperparameter + '.png')}"
    )


# ============================================================
# MAIN FUNCTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "hyperparameter",
        type=str,
        choices=[
            "regularization",
            "sample_size",
            "initialization",
            "width"
        ],
        help="Choose hyperparameter experiment"
    )

    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Plot previously saved results without training"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed"
    )

    args = parser.parse_args()

    if args.seed is not None:

        torch.manual_seed(args.seed)

    hyperparameter = args.hyperparameter

    print("Experiment:", hyperparameter)

    print(
        "Maximum iterations:",
        training_conf_rf['n_iters']
    )

    if not args.plot_only:

        if hyperparameter == "regularization":

            training_regularization(
                training_conf_rf
            )

        elif hyperparameter == "sample_size":

            training_sample_size(
                training_conf_rf
            )

        elif hyperparameter == "initialization":

            training_initialization(
                training_conf_rf
            )

        elif hyperparameter == "width":

            training_width(
                training_conf_rf
            )

    plot_curves(
        training_conf_rf,
        hyperparameter
    )

    print("Complete the task!")