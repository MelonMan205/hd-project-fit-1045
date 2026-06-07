#ifndef NETWORK_HPP
#define NETWORK_HPP

#include "splashkit-arrays.h"
#include "layer.hpp"

class network
{
    dynamic_array<layer> layers;
    double learning_rate;

public:
    /*
    function network

    builds the ffn with input hidden and output layers from user settings

        @param num_layers_input - number of hidden layers
        @param num_neurons_per_layer_input - neurons in each hidden layer
        @param learning_rate_input - learning rate for training

    */
    network(int num_layers_input, int num_neurons_per_layer_input, double learning_rate_input)
    {
        int num_layers = num_layers_input;
        int num_neurons_per_layer = num_neurons_per_layer_input;
        this->learning_rate = learning_rate_input;

        // add the first hidden layer
        add(layers, layer(784, num_neurons_per_layer));

        // build hidden layers
        for (int i = 1; i < num_layers; i++)
        {
            add(layers, layer(num_neurons_per_layer, num_neurons_per_layer));
        }

        // add the output layer
        add(layers, layer(num_neurons_per_layer, 10, true));
    }

    /*
    function compute_loss

    sums squared error between correct label and network output

        @param correct - one hot label vector
        @param outputs - softmax output vector

        @returns loss - total squared error double

    */
    double compute_loss(dynamic_array<double> const &correct, dynamic_array<double> const &outputs)
    {
        double loss = 0;
        for (int i = 0; i < length(correct); i++)
        {
            loss += std::pow((correct[i] - outputs[i]), 2);
        }

        return loss;
    }

    /*
    function progress_epoch

    runs one forward and backward pass on a single training sample

        @param inputs - flattened image input vector
        @param label - one hot label vector

        @returns loss - loss value after this pass

    */
    double progress_epoch(dynamic_array<double> &inputs, dynamic_array<double> &label)
    {
        dynamic_array<double> current_inputs = inputs;

        // forward pass through all layers
        for (int i = 0; i < length(layers); i++)
        {
            layer &this_layer = layers[i];

            this_layer.forward_pass(current_inputs);
            current_inputs = this_layer.get_outputs();
        }

        layer &output_layer = layers[length(layers) - 1];

        output_layer.softmax();

        dynamic_array<double> output_layer_outputs = output_layer.get_outputs();

        // output deltas y_hat minus y
        dynamic_array<double> deltas_output;

        for (int i = 0; i < length(output_layer_outputs); i++)
        {
            add(deltas_output, output_layer_outputs[i] - label[i]);
        }

        dynamic_array<neuron> &output_neurons = output_layer.get_neurons();
        for (int i = 0; i < length(deltas_output); i++)
        {
            output_neurons[i].get_delta() = deltas_output[i];
        }

        dynamic_array<dynamic_array<dynamic_array<double>>> fwd_weights;
        for (int i = 0; i < length(layers); i++)
        {
            add(fwd_weights, layers[i].get_weights());
        }

        // backpropagate deltas through hidden layers
        for (int i = length(layers) - 2; i >= 0; i--)
        {
            layer &this_layer = layers[i];
            dynamic_array<double> const &delta_next = layers[i + 1].get_deltas();

            if (i == 0)
            {
                this_layer.propagate_deltas(inputs, fwd_weights[i + 1], delta_next);
                break;
            }

            layer &prev_layer = layers[i - 1];
            this_layer.propagate_deltas(prev_layer.get_outputs(), fwd_weights[i + 1], delta_next);
        }

        // update output layer weights
        output_layer.output_backward_pass(learning_rate, deltas_output, layers[length(layers) - 2].get_outputs());

        // update hidden layer weights
        for (int i = length(layers) - 2; i >= 0; i--)
        {
            layer &this_layer = layers[i];

            if (i == 0)
            {
                this_layer.apply_backward_updates(learning_rate, inputs);
                break;
            }

            layer &prev_layer = layers[i - 1];
            this_layer.apply_backward_updates(learning_rate, prev_layer.get_outputs());
        }

        double loss = compute_loss(label, layers[length(layers) - 1].get_outputs());

        return loss;
    }

    /*
    function predict

    runs forward pass and returns index of highest softmax output

        @param input - flattened image input vector
        @param confidence - optional pointer to store max softmax value

        @returns max_idx - predicted digit index

    */
    int predict(dynamic_array<double> input, double *confidence = nullptr)
    {
        dynamic_array<double> current_inputs = input;
        for (int i = 0; i < length(layers); i++)
        {
            layer &this_layer = layers[i];

            this_layer.forward_pass(current_inputs);
            current_inputs = this_layer.get_outputs();
        }

        layer &output_layer = layers[length(layers) - 1];

        output_layer.softmax();

        dynamic_array<double> final_out = output_layer.get_outputs();

        double max = final_out[0];
        int max_idx = 0;

        for (int i = 0; i < length(final_out); i++)
        {
            if (final_out[i] > max)
            {
                max = final_out[i];
                max_idx = i;
            }
        }

        if (confidence)
            *confidence = max;

        return max_idx;
    }

    dynamic_array<layer> &get_layers()
    {
        return layers;
    }

    dynamic_array<layer> const &get_layers() const
    {
        return layers;
    }

    double get_learning_rate() const
    {
        return learning_rate;
    }
};

#endif
