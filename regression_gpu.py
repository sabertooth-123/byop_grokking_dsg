import math
import torch
import argparse
import numpy as np
import os  # CHANGED

from tqdm import tqdm
from neural_networks import OhlReLU
from training_conf import (
    training_conf_rf,
    training_conf_nt,
    training_conf_full
)


# CHANGED: Select GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


def data_generation(d_input, n_train, n_test,
                    m_teacher, zero_teacher=False):
    """
    Training and testing data generation
    """

    if zero_teacher:

        x_train = torch.randn(n_train, d_input)
        y_train = torch.zeros(x_train.size(0), 1).detach()

        x_test = torch.randn(n_test, d_input)
        y_test = torch.zeros(x_test.size(0), 1).detach()

    else:

        teacher = OhlReLU(
            d_input=d_input,
            m_hidden=m_teacher,
            d_output=1,
            bias_hidden=False,
            bias_output=False,
            single_neuron=True,
            ntk_init=False
        )

        for param in teacher.predict.parameters():
            print(param)

        x_train = torch.randn(n_train, d_input)
        y_train = teacher(x_train).detach()

        x_test = torch.randn(n_test, d_input)
        y_test = teacher(x_test).detach()

    # CHANGED: Move data to GPU
    return (
        x_train.to(device),
        y_train.to(device),
        x_test.to(device),
        y_test.to(device)
    )


def training(training_conf):
    """
    Training a student network by gradient descent
    with weight decay
    """

    d_input = training_conf['d_input']
    n_train = training_conf['n_train']
    n_test = training_conf['n_test']
    m_teacher = training_conf['m_teacher']
    zero_teacher = training_conf['zero_teacher']
    m_student = training_conf['m_student']
    n_iters = training_conf['n_iters']
    n_rounds = training_conf['n_rounds']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    weight_decay = training_conf['weight_decay']
    threshold = training_conf['threshold']
    random_feature = training_conf['random_feature']
    tangent_kernel = training_conf['tangent_kernel']

    losses_matrix = np.zeros([n_rounds, n_iters])
    losses_test_matrix = np.zeros([n_rounds, n_iters])

    losses_at_grokking = np.zeros(n_rounds)
    norm_of_weights = np.zeros(n_rounds)

    # CHANGED: Track memorization and generalization times
    t1_matrix = np.full(n_rounds, -1, dtype=int)
    t2_matrix = np.full(n_rounds, -1, dtype=int)

    # CHANGED: Automatically create output directories
    if random_feature:
        save_path = "optimization_data/rf"

    elif tangent_kernel:
        save_path = "optimization_data"

    else:
        save_path = "optimization_data/both_layers"

    os.makedirs(save_path, exist_ok=True)

    for n_iter in range(n_rounds):

        print(f"Start running ID={n_iter + 1}.")

        # CHANGED: Reproducible initialization
        torch.manual_seed(42 + n_iter)

        x_train, y_train, x_test, y_test = data_generation(
            d_input,
            n_train,
            n_test,
            m_teacher,
            zero_teacher=zero_teacher
        )

        if random_feature:

            init_hidden_scale = 1 / math.sqrt(
                d_input * m_student
            )

            init_output_scale = 1

        else:

            init_hidden_scale = 1 / math.sqrt(d_input)
            init_output_scale = 1 / math.sqrt(m_student)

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
        ).to(device)  # CHANGED

        # Freeze hidden layer for random features
        if random_feature:

            for param in student.hidden.parameters():
                param.requires_grad = False

        # Freeze output layer for tangent kernel
        elif tangent_kernel:

            for param in student.predict.parameters():
                param.requires_grad = False

        optimizer = torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                student.parameters()
            ),
            lr=step_size,
            weight_decay=weight_decay
        )

        loss_func = torch.nn.MSELoss(reduction='mean')

        losses = np.zeros(n_iters)
        losses_test = np.zeros(n_iters)

        # CHANGED: No gradients needed for initial evaluation
        with torch.no_grad():

            init_tr_loss = loss_func(
                student(x_train), y_train
            )

            init_te_loss = loss_func(
                student(x_test), y_test
            )

        print(f"Initial train loss: {init_tr_loss.item()}")
        print(f"Initial test loss: {init_te_loss.item()}")

        zero_tr_loss = True
        zero_te_loss = True

        for it in tqdm(range(n_iters)):

            # Forward pass
            prediction = student(x_train)

            # Training loss
            loss = loss_func(prediction, y_train)

            # CHANGED: Disable gradient calculation for testing
            with torch.no_grad():

                prediction_test = student(x_test)

                loss_test = loss_func(
                    prediction_test, y_test
                )

            # CHANGED: Convert GPU tensors to Python numbers
            train_value = loss.item()
            test_value = loss_test.item()

            # Check memorization
            if train_value <= threshold and zero_tr_loss:

                print(
                    f"Reach overfitting with test loss "
                    f"{test_value}"
                )

                losses_at_grokking[n_iter] = test_value

                # CHANGED: Record t1
                t1_matrix[n_iter] = it

                print(f"Memorization time t1 = {it}")

                total_norm = 0.0

                with torch.no_grad():

                    for param in student.parameters():

                        if param.requires_grad:

                            total_norm += (
                                torch.norm(param) ** 2
                            ).item()

                norm_of_weights[n_iter] = total_norm

                zero_tr_loss = False

            # CHANGED: GPU-compatible loss storage
            losses[it] = train_value
            losses_test[it] = test_value

            # Check generalization
            if test_value <= threshold and zero_te_loss:

                print("Reach good generalization")

                # CHANGED: Record t2
                t2_matrix[n_iter] = it

                print(f"Generalization time t2 = {it}")

                if t1_matrix[n_iter] >= 0:

                    delay = (
                        t2_matrix[n_iter]
                        - t1_matrix[n_iter]
                    )

                    print(f"Grokking delay = {delay}")

                zero_te_loss = False

                break

            # Gradient descent
            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

        losses_matrix[n_iter, :] = losses

        losses_test_matrix[n_iter, :] = losses_test

        # CHANGED: Simplified CSV saving
        np.savetxt(
            os.path.join(save_path, "losses.csv"),
            losses_matrix,
            delimiter=","
        )

        np.savetxt(
            os.path.join(save_path, "losses_test.csv"),
            losses_test_matrix,
            delimiter=","
        )

        np.savetxt(
            os.path.join(save_path, "losses_at_grokking.csv"),
            losses_at_grokking,
            delimiter=","
        )

        np.savetxt(
            os.path.join(save_path, "norm_of_weights.csv"),
            norm_of_weights,
            delimiter=","
        )

        # CHANGED: Save t1 and t2
        np.savetxt(
            os.path.join(save_path, "t1.csv"),
            t1_matrix,
            delimiter=",",
            fmt="%d"
        )

        np.savetxt(
            os.path.join(save_path, "t2.csv"),
            t2_matrix,
            delimiter=",",
            fmt="%d"
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        type=str,
        choices=["rf", "nt", "full"],
        help="Select model configuration"
    )

    args = parser.parse_args()

    if args.model == "rf":

        training_conf = training_conf_rf

    elif args.model == "nt":

        training_conf = training_conf_nt

    elif args.model == "full":

        training_conf = training_conf_full

    training(training_conf)

    print("Complete the task!")