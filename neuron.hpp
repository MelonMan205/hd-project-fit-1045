#ifndef NEURON_HPP
#define NEURON_HPP

#include "splashkit.h"
#include "splashkit-arrays.h"
#include "ffn_math.hpp"

class neuron
{
    dynamic_array<double> weights;
    double bias;
    double activation;
    double delta;

public:
    // methods
    // getters

    double &get_activation()
    {
        return activation;
    }

    double &get_delta()
    {
        return delta;
    }

    /*
    funciton sigmoid

    returns the sigmoid of the input

        @param input - input double

        @returns result - sigmoid of input double

    */
    double sigmoid(double const &input)
    {
        return 1 / (1 + std::exp(-input));
    }

    /*
    function compute_activation

    computes the activation of this neuron using sigmoid on weighted input

        @param input - input vector from previous layer

    */
    void compute_activation(dynamic_array<double> &input)
    {
        double z1 = dot_product(weights, input) + bias;
        activation = sigmoid(z1);
    }

    /*
    function compute_activation_linear

    computes the activation of this neuron without sigmoid for output layer

        @param input - input vector from previous layer

    */
    void compute_activation_linear(dynamic_array<double> &input)
    {
        activation = dot_product(weights, input) + bias;
    }

    /*
    function propagate_delta

    stores the backprop delta using sigmoid derivative

        @param delta_next - weighted delta coming from next layer

    */
    void propagate_delta(double const &delta_next)
    {
        delta = delta_next * activation * (1 - activation);
    }

    /*
    function gradients_for

    builds weight gradient vector from stored delta and input

        @param input - input vector used in forward pass

        @returns gradients - gradient vector for weights

    */
    dynamic_array<double> gradients_for(dynamic_array<double> const &input)
    {
        dynamic_array<double> gradients;
        for (int i = 0; i < length(input); i++)
        {
            add(gradients, delta * input[i]);
        }
        return gradients;
    }

    /*
    function compute_gradients

    propagates delta then returns weight gradients for hidden neurons

        @param input - input vector from previous layer
        @param delta_next - incoming delta from next layer

        @returns gradients - gradient vector for weights

    */
    dynamic_array<double> compute_gradients(dynamic_array<double> const &input, double const &delta_next)
    {
        propagate_delta(delta_next);
        return gradients_for(input);
    }

    /*
    function compute_output_gradients

    builds weight gradients for output layer no sigmoid derivative needed

        @param input - input vector from previous layer
        @param delta_next - precomputed output delta y_hat minus y

        @returns gradients - gradient vector for weights

    */
    dynamic_array<double> compute_output_gradients(dynamic_array<double> const &input, double const &delta_next)
    {
        dynamic_array<double> gradients;
        delta = delta_next;
        for (int i = 0; i < length(input); i++)
        {
            add(gradients, delta * input[i]);
        }
        return gradients;
    }

    /*
    function update_weights

    applies gradient descent step to all weights

        @param learning_rate - step size double
        @param gradients - gradient vector for weights

    */
    void update_weights(double const &learning_rate, dynamic_array<double> const &gradients)
    {
        for (int i = 0; i < length(weights); i++)
        {
            weights[i] -= learning_rate * gradients[i];
        }
    }

    /*
    function update_bias

    applies gradient descent step to bias

        @param learning_rate - step size double
        @param delta_next - delta value for this neuron

    */
    void update_bias(double const &learning_rate, double const &delta_next)
    {
        bias -= learning_rate * delta_next;
    }

    dynamic_array<double> &get_weights()
    {
        return weights;
    }

    dynamic_array<double> get_weights() const
    {
        return weights;
    }

    /*
    function neuron

    creates a neuron with xavier initialised weights and zero bias

        @param num_inputs - number of incoming weights

    */
    neuron(int num_inputs)
    {
        for (int i = 0; i < num_inputs; i++)
        {
            add(weights, sample_xav(-1.0 / std::sqrt(num_inputs), 1.0 / std::sqrt(num_inputs)));
        }

        bias = 0;
    }

    double &get_bias()
    {
        return bias;
    }

    double get_bias() const
    {
        return bias;
    }

    /*
    function set_weights

    replaces weight vector when loading from model file

        @param weights - new weight vector

    */
    void set_weights(dynamic_array<double> weights)
    {
        this->weights = weights;
    }

    /*
    function set_bias

    replaces bias when loading from model file

        @param bias - new bias value

    */
    void set_bias(double bias)
    {
        this->bias = bias;
    }
};

#endif
