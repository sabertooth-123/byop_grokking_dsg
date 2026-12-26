import math
import torch
import argparse
import numpy as np

from tqdm import tqdm

from neural_networks import OhlReLU

from training_conf import (
    training_conf_rf,
    training_conf_nt,
    training_conf_full
)

def data_generation(d_input, n_train, n_test, m_teacher, zero_teacher=False):
    """
    training and testing data generation
    """
    if zero_teacher:
        x_train = torch.randn(n_train, d_input)
        y_train = torch.zeros(x_train.size(0),1).detach()
        x_test = torch.randn(n_test, d_input)
        y_test = torch.zeros(x_test.size(0), 1).detach()
    else:
        teacher = OhlReLU(d_input=d_input, m_hidden=m_teacher, d_output=1, bias_hidden=False,bias_output=False, single_neuron=True, ntk_init=False)

        for param in teacher.predict.parameters():
            print(param)
        x_train = torch.randn(n_train, d_input)
        y_train = teacher(x_train).detach()
        x_test = torch.randn(n_test, d_input)
        y_test = teacher(x_test).detach()

    return x_train, y_train, x_test, y_test

def training(training_conf):
    """
    training a student network by gradient descent with weight decay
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

    for n_iter in range(n_rounds):

        print(f"Start running ID={n+iter+1}.")

        x_train, y_train, x_test, y_test = data_generation(d_input, n_train, n_test, m_teacher, zero_teacher=zero_teacher)

        if random_feature:
            init_hidden_scale = 1/math.sqrt(d_input)
            init_output_scale = 1

        else:
            init_hidden_scale = 1/math.sqrt(d_input)
            init_output_scale = 1/math.sqrt(m_student)
        student = OhlReLU(d_input=d_input, m_hidden=m_student, d_output=1,
                          init_hidden_scale=init_hidden_scale, init_output_scale=init_output_scale,
                          bias_hidden=False, bias_output=False, single_neuron=False, ntk_init=ntk_init)

        if random_feature:
            for param in student.hidden.parameters():
                param.requires_grad = False
        elif tangent_kernel:
            for param in student.predict.parameters():
                param.requires_grad = False

        optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, student.parameters()), lr=step_size, weight_decay=weight_decay)

        loss_func = torch.nn.MSELoss(reduction='mean')

        losses = np.zeros(n_iters)
        losses_test = np.zeros(n_iters)

        init_tr_loss = loss_func(student(x_train), y_train)
        init_te_loss = loss_func(student(x_test), y_test)
        print(f"initial train loss: {init_tr_loss}")
        print(f"initial test loss: {init_te_loss}")

        zero_tr_loss = True
        zero_te_loss = True
        for it in tqdm(range(n_iters)):
            prediction = student(x_train)
            loss = loss_func(prediction, y_train)
            prediction_test = student(x_test)
            loss_test = loss_func(prediction_test, y_test)

            if (loss <= threshold and zero_tr_loss):
                print(f"reach overfitting with test loss {loss_test}")
                losses_at_grokking[n_iter] = loss_test
                total_norm = 0.0
                for param in student.parameters():
                    if param.requires_grad:
                        total_norm += torch.norm(param) ** 2
                norm_of_weights[n_iter] = total_norm
                zero_tr_loss = False

            losses[it] = loss.data.numpy()
            losses_test[it] = loss_test.data.numpy()

            if (loss_test <= threshold and zero_te_loss):
                print(f"reach good generalization")
                zero_te_loss = False
                break

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        losses_matrix[n_iter, :] = losses
        losses_test_matrix[n_iter, :] = losses_test

        if random_feature:
            np.savetxt("optimization_data/rf/losses.csv", losses_matrix, delimiter=",")
            np.savetxt("optimization_data/rf/losses_test.csv", losses_test_matrix, delimiter=",")
            np.savetxt('optimization_data/rf/losses_at_grokking.csv', losses_at_grokking, delimiter=",")
            np.savetxt('optimization_data/rf/norm_of_weights.csv', norm_of_weights, delimiter=",")
        elif tangent_kernel:
            np.savetxt("optimization_data/losses.csv", losses_matrix, delimiter=",")
            np.savetxt("optimization_data/losses_test.csv", losses_test_matrix, delimiter=",")
            np.savetxt('optimization_data/losses_at_grokking.csv', losses_at_grokking, delimiter=",")
            np.savetxt('optimization_data/norm_of_weights.csv', norm_of_weights, delimiter=",")
        else:
            np.savetxt("optimization_data/both_layers/losses.csv", losses_matrix, delimiter=",")
            np.savetxt("optimization_data/both_layers/losses_test.csv", losses_test_matrix, delimiter=",")
            np.savetxt('optimization_data/both_layers/losses_at_grokking.csv', losses_at_grokking, delimiter=",")
            np.savetxt('optimization_data/both_layers/norm_of_weights.csv', norm_of_weights, delimiter=",")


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
        training_conf = None
        raise ValueError(f"we only support training configurations of rf, nt and full")

    training(training_conf)
    print("Complete the task!")
