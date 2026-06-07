#ifndef LAYER_HPP
#define LAYER_HPP

#include "splashkit.h"
#include "splashkit-arrays.h"
#include "ffn_math.hpp"
#include "neuron.hpp"

class layer
{
    dynamic_array<neuron> neurons;
    dynamic_array<double> outputs;
    int num_inputs;
    bool linear;

public:
    /*
    function layer

    constructor; builds a layer with given number of neurons each connected to num_inputs

        @param num_inputs - size of input vector
        @param num_neurons - number of neurons in layer
        @param linear - true for output layer false for sigmoid hidden layers

    */
    layer(int num_inputs, int num_neurons, bool linear = false)
    {
        this->linear = linear;
        for (int i = 0; i < num_neurons; i++)
        {
            add(neurons, neuron(num_inputs));
        }
    }

    /*
    function forward_pass

    runs forward pass for every neuron and stores activations in outputs

        @param inputs - input vector for this layer

    */
    void forward_pass(dynamic_array<double> &inputs)
    {
        outputs.clear();

#pragma omp parallel for
        for (int i = 0; i < length(neurons); i++)
        {
            if (linear)
            {
                neurons[i].compute_activation_linear(inputs);
            }
            else
            {
                neurons[i].compute_activation(inputs);
            }
        }

        for (int i = 0; i < length(neurons); i++)
        {
            add(outputs, neurons[i].get_activation());
        }
    }

    /*
    function propagate_deltas

    backpropagates deltas from next layer into each neuron in this layer

        @param inputs - outputs from previous layer used in forward pass
        @param weights_next - weight matrix of next layer
        @param delta_next - delta vector from next layer

    */
    void propagate_deltas(dynamic_array<double> const &inputs, dynamic_array<dynamic_array<double>> const &weights_next, dynamic_array<double> const &delta_next)
    {
#pragma omp parallel for
        for (int i = 0; i < length(neurons); i++)
        {
            double delta = 0;
            for (int j = 0; j < length(delta_next); j++)
            {
                delta += delta_next[j] * weights_next[j][i];
            }
            neurons[i].propagate_delta(delta);
        }
    }

    /*
    function apply_backward_updates

    updates weights and biases for all neurons using stored deltas

        @param learning_rate - step size double
        @param inputs - outputs from previous layer

    */
    void apply_backward_updates(double learning_rate, dynamic_array<double> const &inputs)
    {
#pragma omp parallel for
        for (int i = 0; i < length(neurons); i++)
        {
            dynamic_array<double> gradients = neurons[i].gradients_for(inputs);
            neurons[i].update_weights(learning_rate, gradients);
            neurons[i].update_bias(learning_rate, neurons[i].get_delta());
        }
    }

    dynamic_array<double> &get_outputs()
    {
        return outputs;
    }

    /*
    function get_weights

    collects weight vector from every neuron into a matrix

        @returns weights - matrix of neuron weight vectors

    */
    dynamic_array<dynamic_array<double>> get_weights()
    {
        dynamic_array<dynamic_array<double>> weights;
        for (int i = 0; i < length(neurons); i++)
        {
            add(weights, neurons[i].get_weights());
        }

        return weights;
    }

    /*
    function get_deltas

    collects delta from every neuron into one vector

        @returns deltas - delta vector for layer

    */
    dynamic_array<double> get_deltas()
    {
        dynamic_array<double> deltas;
        for (int i = 0; i < length(neurons); i++)
        {
            add(deltas, neurons[i].get_delta());
        }

        return deltas;
    }

    /*
    function softmax

    converts raw output activations into probability distribution

    */
    void softmax()
    {
        dynamic_array<double> result;
        double sum = 0;
        for (int i = 0; i < length(outputs); i++)
        {
            sum += std::exp(outputs[i]);
        }

        for (int i = 0; i < length(neurons); i++)
        {
            add(result, (std::exp(outputs[i]) / sum));
        }

        outputs = result;
    }

    /*
    function output_backward_pass

    updates output layer weights using precomputed output deltas

        @param learning_rate - step size double
        @param deltas_output - output delta vector y_hat minus y
        @param prev_layer_outputs - activations from layer before output

    */
    void output_backward_pass(double learning_rate, dynamic_array<double> deltas_output, dynamic_array<double> prev_layer_outputs)
    {
#pragma omp parallel for
        for (int i = 0; i < length(neurons); i++)
        {

            dynamic_array<double> gradients;

            gradients = neurons[i].compute_output_gradients(prev_layer_outputs, deltas_output[i]);

            neurons[i].update_weights(learning_rate, gradients);
            neurons[i].update_bias(learning_rate, deltas_output[i]);
        }
    }

    dynamic_array<neuron> &get_neurons()
    {
        return neurons;
    }

    dynamic_array<neuron> const &get_neurons() const
    {
        return neurons;
    }

    int num_neurons() const
    {
        return length(neurons);
    }

    bool is_linear() const
    {
        return linear;
    }
};

#endif
