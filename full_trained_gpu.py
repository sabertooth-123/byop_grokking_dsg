import numpy as np
import torch
import math
from tqdm import tqdm
import copy
import matplotlib.pyplot as plt
import argparse

from neural_networks import OhlReLU
from training_conf import training_conf_full


# GPU CHANGE
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


def generate_data(n_train, n_test, d_input, seed_train=0, seed_test=0):

    gen_train = torch.Generator(device='cpu')
    gen_train.manual_seed(seed_train)

    gen_test = torch.Generator(device='cpu')
    gen_test.manual_seed(seed_test)

    x_train = torch.randn(
        n_train, d_input, generator=gen_train
    )

    y_train = torch.zeros(
        x_train.size(0), 1
    ).detach()

    x_test = torch.randn(
        n_test, d_input, generator=gen_test
    )

    y_test = torch.zeros(
        x_test.size(0), 1
    ).detach()

    # GPU CHANGE
    return (
        x_train.to(device),
        y_train.to(device),
        x_test.to(device),
        y_test.to(device)
    )


def train_regularization(
    training_conf,
    lambda_choices,
    t1_adr,
    t2_adr,
    t_diff_adr
):

    d_input = training_conf['d_input']
    n_train = training_conf['n_train']
    n_test = training_conf['n_test']
    m_student = training_conf['m_student']
    n_iters = training_conf['n_iters']
    step_size = training_conf['step_size']
    ntk_init = training_conf['ntk_init']
    threshold = training_conf['threshold']

    n_rounds = 10

    t_diffs_matrix = np.zeros(
        [len(lambda_choices), n_rounds]
    )

    t1s_matrix = np.zeros(
        [len(lambda_choices), n_rounds]
    )

    t2s_matrix = np.zeros(
        [len(lambda_choices), n_rounds]
    )

    for lambda_id in range(len(lambda_choices)):

        lambda_choice = lambda_choices[lambda_id]

        print(f"using weight decay: {lambda_choice}")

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
        )

        seed_train = 1
        seed_test = 2

        t_diffs = []
        t1s = []
        t2s = []

        for n_round in range(n_rounds):

            print(f"test ID: {n_round}")

            # GPU CHANGE
            student_copy = copy.deepcopy(student).to(device)

            loss_func = torch.nn.MSELoss(reduction='mean')

            optimizer = torch.optim.SGD(
                student_copy.parameters(),
                lr=step_size,
                weight_decay=lambda_choice
            )

            x_train, y_train, x_test, y_test = generate_data(
                n_train,
                n_test,
                d_input,
                seed_train=seed_train,
                seed_test=seed_test
            )

            # GPU CHANGE
            with torch.no_grad():

                print(
                    f"initial training loss: "
                    f"{loss_func(student_copy(x_train), y_train)}"
                )

                print(
                    f"initial test loss: "
                    f"{loss_func(student_copy(x_test), y_test)}"
                )

            not_overfit = True
            not_generalize = True

            t1 = 0
            t2 = 0

            for iter in tqdm(range(n_iters)):

                prediction = student_copy(x_train)

                loss = loss_func(prediction, y_train)

                # GPU CHANGE
                with torch.no_grad():

                    prediction_test = student_copy(x_test)

                    loss_test = loss_func(
                        prediction_test,
                        y_test
                    )

                if (loss <= threshold and not_overfit):

                    t1 = iter

                    print("t1:", t1)

                    not_overfit = False

                if (loss_test <= threshold and not_generalize):

                    t2 = iter

                    print("t2:", t2)

                    not_generalize = False

                    break

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

            seed_train += 1000
            seed_test += 1000

            t1s.append(t1)
            t2s.append(t2)

            t_diffs.append(t2 - t1)

        t1s_matrix[lambda_id, :] = t1s

        t2s_matrix[lambda_id, :] = t2s

        t_diffs_matrix[lambda_id, :] = t_diffs

    np.save(t_diff_adr, t_diffs_matrix)
    np.save(t1_adr, t1s_matrix)
    np.save(t2_adr, t2s_matrix)


def evaluate_regularization(
    lambda_choices,
    t1_adr,
    t2_adr,
    t_diff_adr,
    plot_adr
):

    t_diffs_matrix = np.load(t_diff_adr)
    t1s_matrix = np.load(t1_adr)
    t2s_matrix = np.load(t2_adr)

    t_diffs_mean = np.mean(t_diffs_matrix, axis=1)
    t_diffs_std = np.sqrt(np.var(t_diffs_matrix, axis=1))

    t1s_mean = np.mean(t1s_matrix, axis=1)
    t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))

    t2s_mean = np.mean(t2s_matrix, axis=1)
    t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))

    plt.figure(figsize=(6, 4))

    # plt.errorbar(lambda_choices, t_diffs_mean,
    #              yerr=t_diffs_std, fmt='o-',
    #              capsize=4, ecolor='red',
    #              elinewidth=1, label=r"$t_2 - t_1$")

    plt.errorbar(
        lambda_choices,
        t1s_mean,
        yerr=t1s_std,
        fmt='x-',
        capsize=4,
        color='blue',
        ecolor='green',
        elinewidth=1,
        label=r"$t_1$"
    )

    plt.errorbar(
        lambda_choices,
        t2s_mean,
        yerr=t2s_std,
        fmt='x-',
        capsize=4,
        color='red',
        ecolor='orange',
        elinewidth=1,
        label=r"$t_2$"
    )

    plt.xscale("log", base=2)

    plt.xlabel(
        r"weight decay $\lambda$",
        fontsize=15
    )

    plt.yscale("log", base=2)

    plt.ylabel("training steps", fontsize=15)

    plt.title(
        r"Dependence on $\lambda$",
        fontsize=15
    )

    plt.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=2,
        alpha=0.8
    )

    plt.tick_params(axis='both', labelsize=12)

    plt.tight_layout()

    plt.legend(fontsize=15)

    plt.savefig(plot_adr)


def train_sample_size(
    training_conf,
    sample_sizes,
    t1_adr,
    t2_adr,
    t_diff_adr
):

    d_input = training_conf['d_input']
    n_test = training_conf['n_test']
    m_student = training_conf['m_student']
    n_iters = training_conf['n_iters']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    weight_decay = training_conf['weight_decay']
    threshold = training_conf['threshold']

    n_rounds = 5

    t_diffs_matrix = np.zeros(
        [len(sample_sizes), n_rounds]
    )

    t1s_matrix = np.zeros(
        [len(sample_sizes), n_rounds]
    )

    t2s_matrix = np.zeros(
        [len(sample_sizes), n_rounds]
    )

    for sample_size_id in range(len(sample_sizes)):

        n_train = sample_sizes[sample_size_id]

        print(f"using sample size: {n_train}")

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
        )

        seed_train = 1
        seed_test = 2

        t_diffs = []
        t1s = []
        t2s = []

        for n_round in range(n_rounds):

            print(f"test ID: {n_round}")

            # GPU CHANGE
            student_copy = copy.deepcopy(student).to(device)

            loss_func = torch.nn.MSELoss(reduction='mean')

            optimizer = torch.optim.SGD(
                student_copy.parameters(),
                lr=step_size,
                weight_decay=weight_decay
            )

            x_train, y_train, x_test, y_test = generate_data(
                n_train,
                n_test,
                d_input,
                seed_train=seed_train,
                seed_test=seed_test
            )

            # GPU CHANGE
            with torch.no_grad():

                print(
                    f"initial training loss: "
                    f"{loss_func(student_copy(x_train), y_train)}"
                )

                print(
                    f"initial test loss: "
                    f"{loss_func(student_copy(x_test), y_test)}"
                )

            not_overfit = True
            not_generalize = True

            t1 = 0
            t2 = 0

            for iter in tqdm(range(n_iters)):

                prediction = student_copy(x_train)

                loss = loss_func(prediction, y_train)

                # GPU CHANGE
                with torch.no_grad():

                    prediction_test = student_copy(x_test)

                    loss_test = loss_func(
                        prediction_test,
                        y_test
                    )

                if (loss <= threshold and not_overfit):

                    t1 = iter

                    print("t1:", t1)

                    not_overfit = False

                if (loss_test <= threshold and not_generalize):

                    t2 = iter

                    print("t2:", t2)

                    not_generalize = False

                    break

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

            seed_train += 1000
            seed_test += 1000

            t1s.append(t1)
            t2s.append(t2)

            t_diffs.append(t2 - t1)

        t1s_matrix[sample_size_id, :] = t1s

        t2s_matrix[sample_size_id, :] = t2s

        t_diffs_matrix[sample_size_id, :] = t_diffs

    np.save(t_diff_adr, t_diffs_matrix)
    np.save(t1_adr, t1s_matrix)
    np.save(t2_adr, t2s_matrix)


def evaluate_sample_size(
    sample_sizes,
    t1_adr,
    t2_adr,
    t_diff_adr,
    plot_adr
):

    t_diffs_matrix = np.load(t_diff_adr)
    t1s_matrix = np.load(t1_adr)
    t2s_matrix = np.load(t2_adr)

    t_diffs_mean = np.mean(t_diffs_matrix, axis=1)
    t_diffs_std = np.sqrt(np.var(t_diffs_matrix, axis=1))

    t1s_mean = np.mean(t1s_matrix, axis=1)
    t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))

    t2s_mean = np.mean(t2s_matrix, axis=1)
    t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))

    plt.figure(figsize=(6, 4))

    # plt.errorbar(sample_sizes, t_diffs_mean,
    #              yerr=t_diffs_std, fmt='o-',
    #              capsize=4, ecolor='red',
    #              elinewidth=1, label=r"$t_2 - t_1$")

    plt.errorbar(
        sample_sizes,
        t1s_mean,
        yerr=t1s_std,
        fmt='x-',
        capsize=4,
        color='blue',
        ecolor='green',
        elinewidth=1,
        label=r"$t_1$"
    )

    plt.errorbar(
        sample_sizes,
        t2s_mean,
        yerr=t2s_std,
        fmt='x-',
        capsize=4,
        color='red',
        ecolor='orange',
        elinewidth=1,
        label=r"$t_2$"
    )

    plt.xscale("log", base=2)

    plt.xlabel(r"sample size $n$", fontsize=15)

    plt.yscale("log", base=2)

    plt.ylabel("training steps", fontsize=15)

    plt.title(r"Dependence on $n$", fontsize=15)

    plt.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=2,
        alpha=0.8
    )

    plt.tick_params(axis='both', labelsize=12)

    plt.tight_layout()

    plt.legend(fontsize=15)

    plt.savefig(plot_adr)


def train_width(
    training_conf,
    widths,
    t1_adr,
    t2_adr,
    t_diff_adr
):

    d_input = training_conf['d_input']
    n_train = training_conf['n_train']
    n_test = training_conf['n_test']
    n_iters = training_conf['n_iters']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    weight_decay = training_conf['weight_decay']
    threshold = training_conf['threshold']

    n_rounds = 10

    t_diffs_matrix = np.zeros(
        [len(widths), n_rounds]
    )

    t1s_matrix = np.zeros(
        [len(widths), n_rounds]
    )

    t2s_matrix = np.zeros(
        [len(widths), n_rounds]
    )

    for width_id in range(len(widths)):

        m_student = widths[width_id]

        print(f"using network width: {m_student}")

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
        )

        seed_train = 1
        seed_test = 2

        t_diffs = []
        t1s = []
        t2s = []

        for n_round in range(n_rounds):

            print(f"test ID: {n_round}")

            # GPU CHANGE
            student_copy = copy.deepcopy(student).to(device)

            loss_func = torch.nn.MSELoss(reduction='mean')

            optimizer = torch.optim.SGD(
                student_copy.parameters(),
                lr=step_size,
                weight_decay=weight_decay
            )

            x_train, y_train, x_test, y_test = generate_data(
                n_train,
                n_test,
                d_input,
                seed_train=seed_train,
                seed_test=seed_test
            )

            # GPU CHANGE
            with torch.no_grad():

                print(
                    f"initial training loss: "
                    f"{loss_func(student_copy(x_train), y_train)}"
                )

                print(
                    f"initial test loss: "
                    f"{loss_func(student_copy(x_test), y_test)}"
                )

            not_overfit = True
            not_generalize = True

            t1 = 0
            t2 = 0

            for iter in tqdm(range(n_iters)):

                prediction = student_copy(x_train)

                loss = loss_func(prediction, y_train)

                # GPU CHANGE
                with torch.no_grad():

                    prediction_test = student_copy(x_test)

                    loss_test = loss_func(
                        prediction_test,
                        y_test
                    )

                if (loss <= threshold and not_overfit):

                    t1 = iter

                    print("t1:", t1)

                    not_overfit = False

                if (loss_test <= threshold and not_generalize):

                    t2 = iter

                    print("t2:", t2)

                    not_generalize = False

                    break

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

            seed_train += 1000
            seed_test += 1000

            t1s.append(t1)
            t2s.append(t2)

            t_diffs.append(t2 - t1)

        t1s_matrix[width_id, :] = t1s

        t2s_matrix[width_id, :] = t2s

        t_diffs_matrix[width_id, :] = t_diffs

    np.save(t_diff_adr, t_diffs_matrix)
    np.save(t1_adr, t1s_matrix)
    np.save(t2_adr, t2s_matrix)


def evaluate_width(
    widths,
    t1_adr,
    t2_adr,
    t_diff_adr,
    plot_adr
):

    t_diffs_matrix = np.load(t_diff_adr)
    t1s_matrix = np.load(t1_adr)
    t2s_matrix = np.load(t2_adr)

    t_diffs_mean = np.mean(t_diffs_matrix, axis=1)
    t_diffs_std = np.sqrt(np.var(t_diffs_matrix, axis=1))

    t1s_mean = np.mean(t1s_matrix, axis=1)
    t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))

    t2s_mean = np.mean(t2s_matrix, axis=1)
    t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))

    plt.figure(figsize=(6, 4))

    # plt.errorbar(widths, t_diffs_mean,
    #              yerr=t_diffs_std, fmt='o-',
    #              capsize=4, ecolor='red',
    #              elinewidth=1, label=r"$t_2 - t_1$")

    plt.errorbar(
        widths,
        t1s_mean,
        yerr=t1s_std,
        fmt='x-',
        capsize=4,
        color='blue',
        ecolor='green',
        elinewidth=1,
        label=r"$t_1$"
    )

    plt.errorbar(
        widths,
        t2s_mean,
        yerr=t2s_std,
        fmt='x-',
        capsize=4,
        color='red',
        ecolor='orange',
        elinewidth=1,
        label=r"$t_2$"
    )

    # plt.xscale("log", base=2)

    plt.xlabel(r"width $m$", fontsize=15)

    plt.yscale("log", base=2)

    plt.ylabel("training steps", fontsize=15)

    plt.title(r"Dependence on $m$", fontsize=15)

    plt.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=2,
        alpha=0.8
    )

    plt.tick_params(axis='both', labelsize=12)

    plt.tight_layout()

    plt.legend(fontsize=15)

    plt.savefig(plot_adr)


def train_initialization(
    training_conf,
    initialization_scales,
    t1_adr,
    t2_adr,
    t_diff_adr
):

    d_input = training_conf['d_input']
    n_train = training_conf['n_train']
    m_student = training_conf['m_student']
    n_test = training_conf['n_test']
    n_iters = training_conf['n_iters']
    ntk_init = training_conf['ntk_init']
    step_size = training_conf['step_size']
    weight_decay = training_conf['weight_decay']
    threshold = training_conf['threshold']

    n_rounds = 10

    t_diffs_matrix = np.zeros(
        [len(initialization_scales), n_rounds]
    )

    t1s_matrix = np.zeros(
        [len(initialization_scales), n_rounds]
    )

    t2s_matrix = np.zeros(
        [len(initialization_scales), n_rounds]
    )

    for scale_id in range(len(initialization_scales)):

        initialization_scale = initialization_scales[scale_id]

        print(
            f"using initialization scale: "
            f"{initialization_scale}"
        )

        init_hidden_scale = (
            math.sqrt(initialization_scale)
            / math.sqrt(d_input)
        )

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
        )

        seed_train = 1
        seed_test = 2

        t_diffs = []
        t1s = []
        t2s = []

        for n_round in range(n_rounds):

            print(f"test ID: {n_round}")

            # GPU CHANGE
            student_copy = copy.deepcopy(student).to(device)

            loss_func = torch.nn.MSELoss(reduction='mean')

            optimizer = torch.optim.SGD(
                student_copy.parameters(),
                lr=step_size,
                weight_decay=weight_decay
            )

            x_train, y_train, x_test, y_test = generate_data(
                n_train,
                n_test,
                d_input,
                seed_train=seed_train,
                seed_test=seed_test
            )

            # GPU CHANGE
            with torch.no_grad():

                print(
                    f"initial training loss: "
                    f"{loss_func(student_copy(x_train), y_train)}"
                )

                print(
                    f"initial test loss: "
                    f"{loss_func(student_copy(x_test), y_test)}"
                )

            not_overfit = True
            not_generalize = True

            t1 = 0
            t2 = 0

            for iter in tqdm(range(n_iters)):

                prediction = student_copy(x_train)

                loss = loss_func(prediction, y_train)

                # GPU CHANGE
                with torch.no_grad():

                    prediction_test = student_copy(x_test)

                    loss_test = loss_func(
                        prediction_test,
                        y_test
                    )

                if (loss <= threshold and not_overfit):

                    t1 = iter

                    print("t1:", t1)

                    not_overfit = False

                if (loss_test <= threshold and not_generalize):

                    t2 = iter

                    print("t2:", t2)

                    not_generalize = False

                    break

                optimizer.zero_grad()

                loss.backward()

                optimizer.step()

            seed_train += 1000
            seed_test += 1000

            t1s.append(t1)
            t2s.append(t2)

            t_diffs.append(t2 - t1)

        t1s_matrix[scale_id, :] = t1s

        t2s_matrix[scale_id, :] = t2s

        t_diffs_matrix[scale_id, :] = t_diffs

    np.save(t_diff_adr, t_diffs_matrix)
    np.save(t1_adr, t1s_matrix)
    np.save(t2_adr, t2s_matrix)


def evaluate_initialization(
    initialization_scales,
    t1_adr,
    t2_adr,
    t_diff_adr,
    plot_adr
):

    t_diffs_matrix = np.load(t_diff_adr)
    t1s_matrix = np.load(t1_adr)
    t2s_matrix = np.load(t2_adr)

    t_diffs_mean = np.mean(t_diffs_matrix, axis=1)
    t_diffs_std = np.sqrt(np.var(t_diffs_matrix, axis=1))

    t1s_mean = np.mean(t1s_matrix, axis=1)
    t1s_std = np.sqrt(np.var(t1s_matrix, axis=1))

    t2s_mean = np.mean(t2s_matrix, axis=1)
    t2s_std = np.sqrt(np.var(t2s_matrix, axis=1))

    plt.figure(figsize=(6, 4))

    # plt.errorbar(initialization_scales, t_diffs_mean,
    #              yerr=t_diffs_std, fmt='o-',
    #              capsize=4, ecolor='red',
    #              elinewidth=1, label=r"$t_2 - t_1$")

    plt.errorbar(
        initialization_scales,
        t1s_mean,
        yerr=t1s_std,
        fmt='x-',
        capsize=4,
        color='blue',
        ecolor='green',
        elinewidth=1,
        label=r"$t_1$"
    )

    plt.errorbar(
        initialization_scales,
        t2s_mean,
        yerr=t2s_std,
        fmt='x-',
        capsize=4,
        color='red',
        ecolor='orange',
        elinewidth=1,
        label=r"$t_2$"
    )

    plt.xscale("log", base=2)

    plt.xlabel(
        r"initialization scale $\nu^{2}$",
        fontsize=15
    )

    ax = plt.gca()

    ax.ticklabel_format(
        axis='y',
        style='sci',
        scilimits=(0, 0)
    )

    plt.ylabel("training steps", fontsize=15)

    plt.title(
        r"Dependence on $\nu^{2}$",
        fontsize=15
    )

    plt.grid(
        True,
        which="both",
        linestyle="--",
        linewidth=2,
        alpha=0.8
    )

    plt.tick_params(axis='both', labelsize=12)

    plt.tight_layout()

    plt.legend(fontsize=15)

    plt.savefig(plot_adr)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "hyperparameter",
        type=str,
        help="which hyperparameter to check"
    )

    parser.add_argument(
        "mode",
        type=str,
        help="to train or to evaluate"
    )

    args = parser.parse_args()

    t_diff_adr = ""
    t1_adr = ""
    t2_adr = ""

    if args.hyperparameter == "regularization":

        t_diff_adr = "optimization_data/full_trained/regularization_t_diffs.npy"
        t1_adr = "optimization_data/full_trained/regularization_t1s.npy"
        t2_adr = "optimization_data/full_trained/regularization_t2s.npy"

        plot_adr = "plots/full_trained/full_trained_regularization.png"

        lambda_choices = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]

        if args.mode == "train":

            train_regularization(
                training_conf_full,
                lambda_choices,
                t1_adr,
                t2_adr,
                t_diff_adr
            )

        elif args.mode == "evaluate":

            evaluate_regularization(
                lambda_choices,
                t1_adr,
                t2_adr,
                t_diff_adr,
                plot_adr
            )

    elif args.hyperparameter == "sample_size":

        t_diff_adr = "optimization_data/full_trained/sample_size_t_diffs.npy"
        t1_adr = "optimization_data/full_trained/sample_size_t1s.npy"
        t2_adr = "optimization_data/full_trained/sample_size_t2s.npy"

        plot_adr = "plots/full_trained/full_trained_sample_size.png"

        sample_sizes = [10, 20, 40, 80, 160]

        if args.mode == "train":

            train_sample_size(
                training_conf_full,
                sample_sizes,
                t1_adr,
                t2_adr,
                t_diff_adr
            )

        elif args.mode == "evaluate":

            evaluate_sample_size(
                sample_sizes,
                t1_adr,
                t2_adr,
                t_diff_adr,
                plot_adr
            )

    elif args.hyperparameter == "width":

        t_diff_adr = "optimization_data/full_trained/width_t_diffs.npy"
        t1_adr = "optimization_data/full_trained/width_t1s.npy"
        t2_adr = "optimization_data/full_trained/width_t2s.npy"

        plot_adr = "plots/full_trained/full_trained_width.png"

        widths = [2000, 2500, 3000, 3500, 4000]

        if args.mode == "train":

            train_width(
                training_conf_full,
                widths,
                t1_adr,
                t2_adr,
                t_diff_adr
            )

        elif args.mode == "evaluate":

            evaluate_width(
                widths,
                t1_adr,
                t2_adr,
                t_diff_adr,
                plot_adr
            )

    elif args.hyperparameter == "initialization":

        t_diff_adr = "optimization_data/full_trained/initialization_t_diffs.npy"
        t1_adr = "optimization_data/full_trained/initialization_t1s.npy"
        t2_adr = "optimization_data/full_trained/initialization_t2s.npy"

        plot_adr = "plots/full_trained/full_trained_initialization.png"

        # initialization_scales = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]

        initialization_scales = [
            0.1, 0.3, 0.9, 2.7, 8.1, 24.3
        ]

        if args.mode == "train":

            train_initialization(
                training_conf_full,
                initialization_scales,
                t1_adr,
                t2_adr,
                t_diff_adr
            )

        elif args.mode == "evaluate":

            evaluate_initialization(
                initialization_scales,
                t1_adr,
                t2_adr,
                t_diff_adr,
                plot_adr
            )