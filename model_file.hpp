#ifndef MODEL_FILE_HPP
#define MODEL_FILE_HPP

#include "splashkit.h"
#include "splashkit-arrays.h"
#include "ffn_math.hpp"
#include "layer.hpp"
#include "neuron.hpp"
#include "network.hpp"
#include <fstream>

/*
function save

writes network architecture weights and biases to a model file

    @param net - trained network to save
    @param path - file path string

*/
void save(network const &net, string path)
{
    std::ofstream f(path);
    if (!f)
        throw "Could not open file for save";

    dynamic_array<layer> const &layers = net.get_layers();
    int num_hidden = length(layers) - 1;
    int neurons_per_hidden = layers[0].num_neurons();

    f << num_hidden << "\n";
    f << neurons_per_hidden << "\n";
    f << net.get_learning_rate() << "\n";
    f << length(layers) << "\n";

    for (int i = 0; i < length(layers); i++)
    {
        f << layers[i].num_neurons() << " " << (layers[i].is_linear() ? 1 : 0) << "\n";

        dynamic_array<neuron> const &neurons = layers[i].get_neurons();
        for (int j = 0; j < length(neurons); j++)
        {
            dynamic_array<double> w = neurons[j].get_weights();
            f << length(w) << "\n";
            for (int k = 0; k < length(w); k++)
                f << w[k] << "\n";
            f << neurons[j].get_bias() << "\n";
        }
    }

    f.close();
}

/*
function load

reads a model file and rebuilds a network with saved weights

    @param path - file path string

    @returns net - loaded network ready for evaluation

*/
network load(string path)
{
    std::ifstream f(path);
    if (!f)
        throw "Could not open file for load";

    int num_hidden;
    int neurons_per_hidden;
    double learning_rate;
    int num_layers;

    f >> num_hidden;
    f >> neurons_per_hidden;
    f >> learning_rate;
    f >> num_layers;

    network net(num_hidden, neurons_per_hidden, learning_rate);

    dynamic_array<layer> &layers = net.get_layers();
    if (num_layers != length(layers))
        throw "Layer count mismatch in model file";

    for (int i = 0; i < length(layers); i++)
    {
        int n_neurons, linear_flag;
        f >> n_neurons >> linear_flag;

        if (n_neurons != layers[i].num_neurons())
            throw "Neuron count mismatch in model file";
        if ((linear_flag == 1) != layers[i].is_linear())
            throw "Layer type mismatch in model file";

        dynamic_array<neuron> &neurons = layers[i].get_neurons();
        for (int j = 0; j < length(neurons); j++)
        {
            int n_weights;
            f >> n_weights;

            dynamic_array<double> w;
            for (int k = 0; k < n_weights; k++)
            {
                double val;
                f >> val;
                add(w, val);
            }

            double b;
            f >> b;

            neurons[j].set_weights(w);
            neurons[j].set_bias(b);
        }
    }

    f.close();
    return net;
}

#endif
