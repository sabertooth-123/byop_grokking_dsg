import numpy as np
import torch
import copy
import math
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.colors

from neural_networks import OhlReLU
from regression import data_generation
from training_conf import training_conf_rf
from helper_functions import last_nonzero_value_and_index

def training_regularization(training_conf): # lambda, weight decay
    """
    training a student network by gradient descent with regularization tuning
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
    losses_matrix = np.zeros([3, n_rounds, n_iters])
    losses_test_matrix = np.zeros([3, n_rounds, n_iters])

    init_hidden_scale = 1 / math.sqrt(d_input * m_student)
    init_output_scale = 1
    student = OhlReLU(d_input=d_input, m_hidden=m_student, d_output=1,
                      init_hidden_scale=init_hidden_scale, init_output_scale=init_output_scale,
                      bias_hidden=False, bias_output=False, single_neuron=False, ntk_init=ntk_init)

    for lambda_id in range(3):
        lambda_choice = lambda_choices[lambda_id]
        student_copy = copy.deepcopy(student)
        for param in student_copy.hidden.parameters():
            param.requires_grad = False
        loss_func = torch.nn.MSELoss(reduction='mean')
        optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, student_copy.parameters()), lr=step_size,
                                    weight_decay=lambda_choice)

        for n_round in range(n_rounds):
            x_train, y_train, x_test, y_test = \
                data_generation(d_input, n_train, n_test, m_teacher, zero_teacher=zero_teacher)

            losses = np.zeros(n_iters)
            losses_test = np.zeros(n_iters)

            init_tr_loss = loss_func(student_copy(x_train), y_train)
            init_te_loss = loss_func(student_copy(x_test), y_test)
            print(f"the initial train loss is {init_tr_loss}")
            print(f"the initial test loss is {init_te_loss}")

            zero_tr_loss = True
            zero_te_loss = True
            for it in tqdm(range(n_iters)):
                prediction = student_copy(x_train)
                loss = loss_func(prediction, y_train)
                prediction_test = student_copy(x_test)
                loss_test = loss_func(prediction_test, y_test)

                if (loss <= threshold and zero_tr_loss):
                    print(f"reach overfitting with test loss {loss_test}")
                    zero_tr_loss = False

                losses[it] = loss.data.numpy()
                losses_test[it] = loss_test.data.numpy()

                if (loss_test <= threshold and zero_te_loss):
                    print(f"reach a good generalization")
                    zero_te_loss = False
                    break

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses_matrix[lambda_id, n_round, :] = losses
            losses_test_matrix[lambda_id, n_round, :] = losses_test

    np.save("optimization_data/hyperparameter/losses.npy", losses_matrix)
    np.save("optimization_data/hyperparameter/losses_test.npy", losses_test_matrix)

def training_sample_size(training_conf): # sample is n
    """
    training a student network by gradient descent with sample size tuning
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
    losses_matrix = np.zeros([3, n_rounds, n_iters])
    losses_test_matrix = np.zeros([3, n_rounds, n_iters])

    init_hidden_scale = 1 / math.sqrt(d_input * m_student)
    init_output_scale = 1
    student = OhlReLU(d_input=d_input, m_hidden=m_student, d_output=1,
                      init_hidden_scale=init_hidden_scale, init_output_scale=init_output_scale,
                      bias_hidden=False, bias_output=False, single_neuron=False, ntk_init=ntk_init)

    for n_train_id in range(3):
        n_train = n_train_choices[n_train_id]
        student_copy = copy.deepcopy(student)
        for param in student_copy.hidden.parameters():
            param.requires_grad = False
        loss_func = torch.nn.MSELoss(reduction='mean')
        optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, student_copy.parameters()), lr=step_size,
                                    weight_decay=weight_decay)

        for n_round in range(n_rounds):
            x_train, y_train, x_test, y_test = \
                data_generation(d_input, n_train, n_test, m_teacher, zero_teacher=zero_teacher)

            losses = np.zeros(n_iters)
            losses_test = np.zeros(n_iters)

            init_tr_loss = loss_func(student_copy(x_train), y_train)
            init_te_loss = loss_func(student_copy(x_test), y_test)
            print(f"the initial train loss is {init_tr_loss}")
            print(f"the initial test loss is {init_te_loss}")

            zero_tr_loss = True
            zero_te_loss = True
            for it in tqdm(range(n_iters)):
                prediction = student_copy(x_train)
                loss = loss_func(prediction, y_train)
                prediction_test = student_copy(x_test)
                loss_test = loss_func(prediction_test, y_test)

                if (loss <= threshold and zero_tr_loss):
                    print(f"reach overfitting with test loss {loss_test}")
                    zero_tr_loss = False

                losses[it] = loss.data.numpy()
                losses_test[it] = loss_test.data.numpy()

                if (loss_test <= threshold and zero_te_loss):
                    print(f"reach a good generalization")
                    zero_te_loss = False
                    break

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses_matrix[n_train_id, n_round, :] = losses
            losses_test_matrix[n_train_id, n_round, :] = losses_test

    np.save("optimization_data/hyperparameter/losses_sample_size.npy", losses_matrix)
    np.save("optimization_data/hyperparameter/losses_test_sample_size.npy", losses_test_matrix)

def training_initialization(training_conf): # nu^2
    """
    training a student network by gradient descent with initialization scale tuning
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
    initializtion_scales = [1, 5, 10]
    losses_matrix = np.zeros([3, n_rounds, n_iters])
    losses_test_matrix = np.zeros([3, n_rounds, n_iters])

    x_train, y_train, x_test, y_test = \
        data_generation(d_input, n_train, n_test, m_teacher, zero_teacher=zero_teacher)

    for scale_id in range(3):
        initialization_scale = initializtion_scales[scale_id]
        init_hidden_scale = 1 / math.sqrt(d_input * m_student)
        init_output_scale = math.sqrt(initialization_scale)
        student = OhlReLU(d_input=d_input, m_hidden=m_student, d_output=1,
                          init_hidden_scale=init_hidden_scale, init_output_scale=init_output_scale,
                          bias_hidden=False, bias_output=False, single_neuron=False, ntk_init=ntk_init)

        for param in student.hidden.parameters():
            param.requires_grad = False
        loss_func = torch.nn.MSELoss(reduction='mean')
        optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, student.parameters()), lr=step_size,
                                    weight_decay=weight_decay)

        for n_round in range(n_rounds):

            losses = np.zeros(n_iters)
            losses_test = np.zeros(n_iters)

            init_tr_loss = loss_func(student(x_train), y_train)
            init_te_loss = loss_func(student(x_test), y_test)
            print(f"the initial train loss is {init_tr_loss}")
            print(f"the initial test loss is {init_te_loss}")

            zero_tr_loss = True
            zero_te_loss = True
            for it in tqdm(range(n_iters)):
                prediction = student(x_train)
                loss = loss_func(prediction, y_train)
                prediction_test = student(x_test)
                loss_test = loss_func(prediction_test, y_test)

                if (loss <= threshold and zero_tr_loss):
                    print(f"reach overfitting with test loss {loss_test}")
                    zero_tr_loss = False

                losses[it] = loss.data.numpy()
                losses_test[it] = loss_test.data.numpy()

                if (loss_test <= threshold and zero_te_loss):
                    print(f"reach a good generalization")
                    zero_te_loss = False
                    break

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses_matrix[scale_id, n_round, :] = losses
            losses_test_matrix[scale_id, n_round, :] = losses_test

    np.save("optimization_data/hyperparameter/losses_initialization.npy", losses_matrix)
    np.save("optimization_data/hyperparameter/losses_test_initialization.npy", losses_test_matrix)

def training_width(training_conf): #dimensions , m
    """
    training a student network by gradient descent with network width tuning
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
    losses_matrix = np.zeros([3, n_rounds, n_iters])
    losses_test_matrix = np.zeros([3, n_rounds, n_iters])

    x_train, y_train, x_test, y_test = \
        data_generation(d_input, n_train, n_test, m_teacher, zero_teacher=zero_teacher)

    for width_id in range(3):
        width = width_choices[width_id]
        init_hidden_scale = 1 / math.sqrt(d_input * width)
        init_output_scale = 1
        student = OhlReLU(d_input=d_input, m_hidden=width, d_output=1,
                          init_hidden_scale=init_hidden_scale, init_output_scale=init_output_scale,
                          bias_hidden=False, bias_output=False, single_neuron=False, ntk_init=ntk_init)

        for param in student.hidden.parameters():
            param.requires_grad = False
        loss_func = torch.nn.MSELoss(reduction='mean')
        optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, student.parameters()), lr=step_size,
                                    weight_decay=weight_decay)

        for n_round in range(n_rounds):

            losses = np.zeros(n_iters)
            losses_test = np.zeros(n_iters)

            init_tr_loss = loss_func(student(x_train), y_train)
            init_te_loss = loss_func(student(x_test), y_test)
            print(f"the initial train loss is {init_tr_loss}")
            print(f"the initial test loss is {init_te_loss}")

            zero_tr_loss = True
            zero_te_loss = True
            for it in tqdm(range(n_iters)):
                prediction = student(x_train)
                loss = loss_func(prediction, y_train)
                prediction_test = student(x_test)
                loss_test = loss_func(prediction_test, y_test)

                if (loss <= threshold and zero_tr_loss):
                    print(f"reach overfitting with test loss {loss_test}")
                    zero_tr_loss = False

                losses[it] = loss.data.numpy()
                losses_test[it] = loss_test.data.numpy()

                if (loss_test <= threshold and zero_te_loss):
                    print(f"reach a good generalization")
                    zero_te_loss = False
                    break

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses_matrix[width_id, n_round, :] = losses
            losses_test_matrix[width_id, n_round, :] = losses_test

    np.save("optimization_data/hyperparameter/losses_width.npy", losses_matrix)
    np.save("optimization_data/hyperparameter/losses_test_width.npy", losses_test_matrix)


def plot_curves(training_conf, hyperparameter):
    """
    plot the training and test curves with hyperparameter tuning
    """
    n_rounds = training_conf['n_iters']
    n_iters = training_conf['n_iters']
    threshold = training_conf['threshold']

    if hyperparameter == "regularization":
        losses_matrix = np.load("optimization_data/hyperparameter/losses.npy")
        losses_test_matrix = np.load("optimization_data/hyperparameter/losses_test.npy")
    elif hyperparameter == "sample_size":
        losses_matrix = np.load("optimization_data/hyperparameter/losses_sample_size.npy")
        losses_test_matrix = np.load("optimization_data/hyperparameter/losses_test_sample_size.npy")
    elif hyperparameter == "initialization":
        losses_matrix = np.load("optimization_data/hyperparameter/losses_initialization.npy")
        losses_test_matrix = np.load("optimization_data/hyperparameter/losses_test_initialization.npy")
    elif hyperparameter == "width":
        losses_matrix = np.load("optimization_data/hyperparameter/losses_width.npy")
        losses_test_matrix = np.load("optimization_data/hyperparameter/losses_test_width.npy")

    e1_lambda_losses = losses_matrix[0, 0, :]
    e2_lambda_losses = losses_matrix[1, 0, :]
    e3_lambda_losses = losses_matrix[2, 0, :]
    e1_lambda_losses_test = losses_test_matrix[0, 0, :]
    e2_lambda_losses_test = losses_test_matrix[1, 0, :]
    e3_lambda_losses_test = losses_test_matrix[2, 0, :]

    plt.figure(figsize=(25, 12))
    log_scale = 10
    max_logindex = math.floor(math.log(n_iters-1, log_scale))
    log_indices = list(range(max_logindex+1))
    indices = np.floor(np.power(log_scale, log_indices))

    last_v1, last_i1 = last_nonzero_value_and_index(e1_lambda_losses_test)
    last_v2, last_i2 = last_nonzero_value_and_index(e2_lambda_losses_test)
    last_v3, last_i3 = last_nonzero_value_and_index(e3_lambda_losses_test)

    indices = np.append(indices, last_i1)
    indices = np.append(indices, last_i2)
    indices = np.append(indices, last_i3)
    indices = np.sort(indices)
    indices = np.array(indices, dtype=int)

    e1_lambda_losses_logindex = [e1_lambda_losses[extract] for extract in indices]
    e1_lambda_losses_test_logindex = [e1_lambda_losses_test[extract] for extract in indices]
    e2_lambda_losses_logindex = [e2_lambda_losses[extract] for extract in indices]
    e2_lambda_losses_test_logindex = [e2_lambda_losses_test[extract] for extract in indices]
    e3_lambda_losses_logindex = [e3_lambda_losses[extract] for extract in indices]
    e3_lambda_losses_test_logindex = [e3_lambda_losses_test[extract] for extract in indices]

    truncation_index = 0
    if hyperparameter == "regularization":

        plt.plot(np.log10(indices), e1_lambda_losses_logindex[truncation_index:], lw=8, color="blue", linestyle='--',
                 label=r"$\lambda=10^{-4}$")
        plt.plot(np.log10(indices), e1_lambda_losses_test_logindex[truncation_index:], lw=8, color="blue",
                 label=r"$\lambda=10^{-4}$")
        plt.plot(np.log10(indices), e2_lambda_losses_logindex[truncation_index:], lw=8, color="red", linestyle='--',
                 label=r"$\lambda=10^{-5}$")
        plt.plot(np.log10(indices), e2_lambda_losses_test_logindex[truncation_index:], lw=8, color="red",
                 label=r"$\lambda=10^{-5}$")
        plt.plot(np.log10(indices), e3_lambda_losses_logindex[truncation_index:], lw=8, color="lightsalmon", linestyle='--',
                 label=r"$\lambda=10^{-6}$")
        plt.plot(np.log10(indices), e3_lambda_losses_test_logindex[truncation_index:], lw=8, color="lightsalmon",
                 label=r"$\lambda=10^{-6}$")

        plt.ylim(ymin=threshold, ymax=0.5)
        plt.yticks(fontsize=60)
        plt.ylabel('square loss', fontsize=60)

        x_labels = [f"$10^{round(i)}$" for i in range(truncation_index, max_logindex + 2)]
        plt.xticks(list(range(truncation_index, max_logindex+2)), x_labels, fontsize=60)
        plt.xlabel('training steps', fontsize=60)
        plt.title(r"Tuning $\lambda$", fontsize=60)
        plt.grid(True, which="both", linestyle="--", linewidth=5, alpha=0.8)
        plt.tight_layout()
        plt.legend(fontsize=50)

        plt.savefig("plots/hyperparameter/regularization.png")

    elif hyperparameter == "sample_size":

        plt.plot(np.log10(indices), e1_lambda_losses_logindex[truncation_index:], lw=8, color="blue", linestyle='--',
                 label=r"$n=100$")
        plt.plot(np.log10(indices), e1_lambda_losses_test_logindex[truncation_index:], lw=8, color="blue",
                 label=r"$n=100$")
        plt.plot(np.log10(indices), e2_lambda_losses_logindex[truncation_index:], lw=8, color="red", linestyle='--',
                 label=r"$n=200$")
        plt.plot(np.log10(indices), e2_lambda_losses_test_logindex[truncation_index:], lw=8, color="red",
                 label=r"$n=200$")
        plt.plot(np.log10(indices), e3_lambda_losses_logindex[truncation_index:], lw=8, color="lightsalmon", linestyle='--',
                 label=r"$n=500$")
        plt.plot(np.log10(indices), e3_lambda_losses_test_logindex[truncation_index:], lw=8, color="lightsalmon",
                 label=r"$n=500$")

        plt.ylim(ymin=threshold, ymax=0.35)
        plt.yticks(fontsize=60)
        plt.ylabel('square loss', fontsize=60)

        x_labels = [f"$10^{round(i)}$" for i in range(truncation_index, max_logindex + 2)]
        plt.xticks(list(range(truncation_index, max_logindex + 2)), x_labels, fontsize=60)
        plt.xlabel('training steps', fontsize=60)
        plt.title(r"Tuning $n$", fontsize=60)
        plt.grid(True, which="both", linestyle="--", linewidth=5, alpha=0.8)
        plt.tight_layout()
        plt.legend(fontsize=50)

        plt.savefig("plots/hyperparameter/sample_size.png")

    elif hyperparameter == "initialization":

        plt.plot(np.log10(indices), e1_lambda_losses_logindex[truncation_index:], lw=8, color="blue", linestyle='--',
                 label=r"$\nu^{2}=1$")
        plt.plot(np.log10(indices), e1_lambda_losses_test_logindex[truncation_index:], lw=8, color="blue",
                 label=r"$\nu^{2}=1$")
        plt.plot(np.log10(indices), e2_lambda_losses_logindex[truncation_index:], lw=8, color="red", linestyle='--',
                 label=r"$\nu^{2}=5$")
        plt.plot(np.log10(indices), e2_lambda_losses_test_logindex[truncation_index:], lw=8, color="red",
                 label=r"$\nu^{2}=5$")
        plt.plot(np.log10(indices), e3_lambda_losses_logindex[truncation_index:], lw=8, color="lightsalmon", linestyle='--',
                 label=r"$\nu^{2}=10$")
        plt.plot(np.log10(indices), e3_lambda_losses_test_logindex[truncation_index:], lw=8, color="lightsalmon",
                 label=r"$\nu^{2}=10$")

        plt.ylim(ymin=threshold, ymax=4)
        plt.yticks(fontsize=60)
        plt.ylabel('square loss', fontsize=60)

        x_labels = [f"$10^{round(i)}$" for i in range(truncation_index, max_logindex + 2)]
        plt.xticks(list(range(truncation_index, max_logindex + 2)), x_labels, fontsize=60)
        plt.xlabel('training steps', fontsize=60)
        plt.title(r"Tuning $\nu^{2}$", fontsize=60)
        plt.grid(True, which="both", linestyle="--", linewidth=5, alpha=0.8)
        plt.tight_layout()
        plt.legend(fontsize=50)

        plt.savefig("plots/hyperparameter/initialization.png")

    elif hyperparameter == "width":

        plt.plot(np.log10(indices), e1_lambda_losses_logindex[truncation_index:], lw=8, color="blue", linestyle='--',
                 label=r"$m=1000$")
        plt.plot(np.log10(indices), e1_lambda_losses_test_logindex[truncation_index:], lw=8, color="blue",
                 label=r"$m=1000$")
        plt.plot(np.log10(indices), e2_lambda_losses_logindex[truncation_index:], lw=8, color="red", linestyle='--',
                 label=r"$m=10000$")
        plt.plot(np.log10(indices), e2_lambda_losses_test_logindex[truncation_index:], lw=8, color="red",
                 label=r"$m=10000$")
        plt.plot(np.log10(indices), e3_lambda_losses_logindex[truncation_index:], lw=8, color="lightsalmon", linestyle='--',
                 label=r"$m=100000$")
        plt.plot(np.log10(indices), e3_lambda_losses_test_logindex[truncation_index:], lw=8, color="lightsalmon",
                 label=r"$m=100000$")

        plt.ylim(ymin=threshold, ymax=0.5)
        plt.yticks(fontsize=60)
        plt.ylabel('square loss', fontsize=60)

        x_labels = [f"$10^{round(i)}$" for i in range(truncation_index, max_logindex + 2)]
        plt.xticks(list(range(truncation_index, max_logindex + 2)), x_labels, fontsize=60)
        plt.xlabel('training steps', fontsize=60)
        plt.title(r"Tuning $m$", fontsize=60)
        plt.grid(True, which="both", linestyle="--", linewidth=5, alpha=0.8)
        plt.tight_layout()
        plt.legend(fontsize=50)

        plt.savefig("plots/hyperparameter/width.png")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("hyperparameter", type=str, default=1, help="which hyperparameter to check")
    args = parser.parse_args()

    losses_adr = ""
    losses_test_adr = ""
    hyperparameter = ""
    if args.hyperparameter == "regularization":
        #training_regularization(training_conf_rf)
        hyperparameter = "regularization"
    elif args.hyperparameter == "sample_size":
        training_sample_size(training_conf_rf)
        hyperparameter = "sample_size"
    elif args.hyperparameter == "initialization":
        # training_initialization(training_conf_rf)
        hyperparameter = "initialization"
    elif args.hyperparameter == "width":
        # training_width(training_conf_rf)
        hyperparameter = "width"
    else:
        hyperparameter = ""
        print("Please request for a valid hyperparameter.")

    plot_curves(training_conf_rf, hyperparameter)
    print("Complete the task!")



