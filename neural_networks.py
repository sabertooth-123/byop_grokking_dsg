import torch
import math

class OhlReLU(torch.nn.Module):
    """
    the class of one-hidden-layer RelU networks
    """

    def __init__(self, d_input, m_hidden, d_output,
                 init_hidden_scale=1, init_output_scale=1,
                 bias_hidden=False, bias_output=False, single_neuron=False, ntk_init=False, **kwargs):
        """
        Parameters and Configurations:
        d_input: input dimension;
        m_hidden: number of hidden neurons / the width of the network;
        d_output: output dimension;
        init_hidden_scale: initialization scale for hidden neurons, i.e.,
            the hidden layer weights are initialized from N(0,init_hidden_scale^2);
        init_output_scale: initialization scale for output neurons, i.e.,
            the output layer weights are initialized from N(0,init_output_scale^2);
        bias_hidden: if True, use bias parameters in hidden layer. Use no bias otherwise;
        bias_output: if True, use bias parameters in output layer. Use no bias otherwise;
        single_neuron: if True, the resulting network is a single ReLU neuron;
        """
        super(OhlReLU, self).__init__()
        self.init_hidden_scale = init_hidden_scale
        self.init_output_scale = init_output_scale

        # Define the hidden layer
        self.hidden = torch.nn.Linear(d_input, m_hidden, bias=bias_hidden)
        # Define hidden layer weights
        torch.nn.init.normal_(self.hidden.weight.data, std=init_hidden_scale)
        if single_neuron:
            self.hidden.weight.data = torch.zeros_like(self.hidden.weight.data)

        # Define hidden layer biases
        if bias_hidden:
            torch.nn.init.normal_(self.hidden.bias.data, std=init_hidden_scale)
            self.hidden.weight.data[0][0] = 1
        # Define the output layer
        self.predict = torch.nn.Linear(m_hidden, d_output, bias=bias_output)
        # Define output layer weights
        if single_neuron:
            self.predict.weight.data = torch.zeros_like(self.predict.weight.data)
            self.predict.weight.data[0][0] = 1
        elif ntk_init:
            # use NTK initialization scheme or standard initialization scheme
            with torch.no_grad():
                self.predict.weight.copy_(
                    torch.randint(0, 2, self.predict.weight.shape, dtype=torch.float) * 2 - 1
                )
                self.predict.weight *= init_output_scale
        else:
            torch.nn.init.normal_(self.predict.weight.data, std=init_output_scale)
        # Define output layer biases
        if bias_output:
            torch.nn.init.normal_(self.predict.bias.data, std=init_output_scale)

        # Define the activation function
        self.activation = kwargs.get('activation', torch.nn.ReLU())

    def forward(self, z):
        z = self.activation(self.hidden(z))
        z = self.predict(z)
        return z


class QuadraticActivation(torch.nn.Module):
    def forward(self, x):
        return x ** 2


class OhlQuad(torch.nn.Module):
    """
    the class of one-hidden-layer quadratic networks
    """

    def __init__(self, d_input, m_hidden, d_output,
                 init_hidden_scale=1, init_output_scale=1,
                 bias_hidden=False, bias_output=False, sparse=False, **kwargs):
        """
        Parameters and Configurations:
        n_feature: input dimension / ambient dimension;
        n_hidden: number of hidden neurons / the width of the network;
        n_output: output dimension;
        init_scale: weights are initialized ~ N(0, init_scale^2/(md)),
                    where d is the input dimension of this layer and m the width;
        bias_hidden: if True, use bias parameters in hidden layer. Use no bias otherwise;
        bias_output: if True, use bias parameters in output layer. Use no bias otherwise;
        single_neuron: if True, the resulting network is a single ReLU neuron;
        sparse: if True, all the neuron weights contain 1 only at the first coordinate and 0's otherwise;
        """
        super(OhlQuad, self).__init__()
        self.init_hidden_scale = init_hidden_scale
        self.init_output_scale = init_output_scale

        # Define the hidden layer
        self.hidden = torch.nn.Linear(d_input, m_hidden, bias=bias_hidden)
        # Define hidden layer weights
        if sparse:
            self.hidden.weight.data = torch.zeros_like(self.hidden.weight.data)
            self.hidden.weight.data[0][0] = 1
        else:
            torch.nn.init.normal_(self.hidden.weight.data, std=init_hidden_scale)

        # Define hidden layer biases
        if bias_hidden:
            torch.nn.init.normal_(self.hidden.bias.data, std=init_hidden_scale)

        # Define the output layer
        self.predict = torch.nn.Linear(m_hidden, d_output, bias=bias_output)
        # Define output layer weights
        self.predict.weight.data = torch.ones_like(self.predict.weight.data)
        self.predict.weight.data *= init_output_scale

        # Define output layer biases
        if bias_output:
            torch.nn.init.normal_(self.predict.bias.data, std=init_output_scale)

        # Define the activation function
        self.activation = kwargs.get('activation', QuadraticActivation())  # ReLU activation of the hidden layer

    def forward(self, z):
        z = self.activation(self.hidden(z))  # non-linear hidden layer
        z = self.predict(z)  # linear output layer
        return z