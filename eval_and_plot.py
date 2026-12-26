import math
import numpy as np
import random
import argparse
import matplotlib.pyplot as plt
from helper_functions import last_nonzero_value_and_index, log_scale
from training_conf import training_conf_rf, training_conf_nt, training_conf_full


def plot_curves(n_rounds, n_iters, multi_rounds=False, random_feature=False, tangent_kernel=False, threshold=1e-3):
    """
    plot the training and test curves for grokking
    """
    if random_feature:
        losses_matrix = np.loadtxt("optimization_data/rf/losses.csv", delimiter=",")
        losses_test_matrix = np.loadtxt("optimization_data/rf/losses_test.csv", delimiter=",")
    elif tangent_kernel:
        losses_matrix = np.loadtxt("optimization_data/losses.csv", delimiter=",")
        losses_test_matrix = np.loadtxt("optimization_data/losses_test.csv", delimiter=",")
    else:
        losses_matrix = np.loadtxt("optimization_data/both_layers/losses.csv", delimiter=",")
        losses_test_matrix = np.loadtxt("optimization_data/both_layers/losses_test.csv", delimiter=",")

    losses_matrix = losses_matrix.reshape(n_rounds, n_iters)
    losses_test_matrix = losses_test_matrix.reshape(n_rounds, n_iters)

    scale = 10
    n_rounds = losses_matrix.shape[0]
    n_iters = losses_matrix.shape[1]
    max_logindex = math.floor(math.log(n_iters, scale))

    loglosses = np.zeros([n_rounds, max_logindex+3])
    loglosses_test = np.zeros([n_rounds, max_logindex+3])

    for iter in range(n_rounds):
        loglosses[iter, :] = log_scale(losses_matrix[iter, :], scale)
        loglosses_test[iter, :] = log_scale(losses_test_matrix[iter, :], scale)

    x_indices = np.zeros(max_logindex+3)
    x_indices[:-2] = range(max_logindex+1)
    x_indices[-1] = max_logindex+1

    if multi_rounds:
        train_mean = np.mean(loglosses, axis=0)
        train_std = np.sqrt(np.var(loglosses, axis=0))
        train_lower = train_mean - train_std
        train_upper = train_mean + train_std

        test_mean = np.mean(loglosses_test, axis=0)
        test_std = np.sqrt(np.var(loglosses_test, axis=0))
        test_lower = test_mean - test_std
        test_upper = test_mean + test_std

        avg_test_loss = np.mean(losses_test_matrix, axis=0)
        avg_last_test_v, avg_last_test_i = last_nonzero_value_and_index(avg_test_loss)
        x_indices[-2] = round(math.log(avg_last_test_i, scale), 2)

    else:
        check_round = random.randint(0, n_rounds-1)
        train_mean = loglosses[check_round, :]
        test_mean = loglosses_test[check_round, :]

        last_v, last_i = last_nonzero_value_and_index(losses_test_matrix[check_round, :])
        x_indices[-2] = round(math.log(last_i, scale), 2)

    plt.figure(figsize=(25, 12))

    plt.plot(x_indices, train_mean, color='red', linewidth=8, label="training loss")
    plt.plot(x_indices, test_mean, color='blue', linewidth=8, label='test loss')

    if multi_rounds:
        plt.fill_between(x_indices, train_lower, train_upper, color="pink", alpha=0.8)
        plt.fill_between(x_indices, test_lower, test_upper, color="slateblue", alpha=0.8)

    x_indices_for_plot = range(max_logindex+2)

    x_labels = [f"$10^{round(i)}$" for i in range(max_logindex+2)]

    # x_labels.append(f"$10^{{{round(x_indices[-1], 2)}}}$")

    plt.xticks(x_indices_for_plot, x_labels)
    plt.xticks(fontsize=60)
    plt.xlabel('training steps', fontsize=60)
    plt.ylim(ymin=threshold)
    plt.ylabel('square loss', fontsize=60)
    plt.yticks(fontsize=60)
    plt.grid(True, which="both", linestyle="--", linewidth=4, alpha=0.8)
    plt.tight_layout()
    plt.legend(fontsize=60)

    if random_feature:
        if multi_rounds:
            plt.savefig("plots/rf/multitest_grokking_rf.png")
        else:
            plt.savefig("plots/rf/grokking_rf.png")

    elif tangent_kernel:
        if multi_rounds:
            plt.savefig("plots/multitest_grokking_ntk.png")
        else:
            plt.savefig("plots/grokking_ntk.png")

    else:
        if multi_rounds:
            plt.savefig("plots/both_layers/multitest_grokking_relu.png")
        else:
            plt.savefig("plots/both_layers/grokking_relu.png")


def eval_losses_at_grokking(random_feature=False, tangent_kernel=False, threshold=1e-2):
    """
    evaluate the test loss when overfitting
    """
    if random_feature:
        losses_at_grokking = np.loadtxt("optimization_data/rf/losses_at_grokking.csv", delimiter=",")
        norm_of_weights = np.loadtxt("optimization_data/rf/norm_of_weights.csv", delimiter=",")

    elif tangent_kernel:
        losses_at_grokking = np.loadtxt("optimization_data/losses_at_grokking.csv", delimiter=",")
        norm_of_weights = np.loadtxt("optimization_data/norm_of_weights.csv", delimiter=",")

    else:
        losses_at_grokking = np.loadtxt("optimization_data/both_layers/losses_at_grokking.csv", delimiter=",")
        norm_of_weights = np.loadtxt("optimization_data/both_layers/norm_of_weights.csv", delimiter=",")

    print(f"the minimum test loss when overfitting is {min(losses_at_grokking)}")

    print(f"the averaged test loss when overfitting is {np.mean(losses_at_grokking)}")

    print(f"the minimum norm of weights when overfitting is {min(norm_of_weights)}")

    print(f"the averaged norm of weights when overfitting is {np.mean(norm_of_weights)}")

    plt.figure(figsize=(10, 6))

    plt.hist(losses_at_grokking, bins=10, edgecolor='black')

    plt.xlabel('Losses', fontsize=20)
    plt.ylabel('Frequency', fontsize=20)

    if random_feature:
        plt.savefig("plots/rf/losses_overfitting.png")
    else:
        plt.savefig("plots/losses_overfitting.png")

    plt.figure(figsize=(10, 6))

    plt.hist(norm_of_weights, bins=10, edgecolor='black')

    plt.xlabel('Norms', fontsize=20)
    plt.ylabel('Frequency', fontsize=20)

    if random_feature:
        plt.savefig("plots/rf/norm_of_weights.png")

    elif tangent_kernel:
        plt.savefig("plots/norm_of_weights.png")

    else:
        plt.savefig("plots/both_layers/norm_of_weights.png")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("model", type=str, default=1, help="RF model")

    args = parser.parse_args()

    if args.model == "rf":
        training_conf = training_conf_rf

    elif args.model == "nt":
        training_conf = training_conf_nt

    elif args.model == "full":
        training_conf = training_conf_full

    else:
        training_conf = {}
        print("Please confirm using NTK, RF or fully trained model.")

    n_iters = training_conf['n_iters']
    n_rounds = training_conf['n_rounds']
    rf = training_conf['random_feature']
    nt = training_conf['tangent_kernel']
    threshold = training_conf['threshold']

    plot_curves(
        n_rounds=n_rounds,
        n_iters=n_iters,
        multi_rounds=False,
        random_feature=rf,
        tangent_kernel=nt,
        threshold=threshold
    )

    plot_curves(
        n_rounds=n_rounds,
        n_iters=n_iters,
        multi_rounds=True,
        random_feature=rf,
        tangent_kernel=nt,
        threshold=threshold
    )

    eval_losses_at_grokking(
        random_feature=rf,
        tangent_kernel=nt,
        threshold=threshold
    )