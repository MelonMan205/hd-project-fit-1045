#include "splashkit.h"
#include "splashkit-arrays.h"
#include "utilities.h"
#include <cmath>
#include <numbers>
#include "parser.hpp"
#include <fstream>

#include "neuron.hpp"
#include "layer.hpp"
#include "network.hpp"
#include "ffn_math.hpp"
#include "model_file.hpp"

/*
function print

writes a line to console when verbose is true

    @param prompt - message string
    @param verbose - whether to print or skip

*/
void print(string prompt, bool verbose = true)
{
    verbose ? write_line(prompt) : ({});
}

/*
function train_network

loops through training data for given epochs and prints loss progress

    @param net - network to train
    @param num_epochs - number of passes through dataset
    @param data - parsed mnist training data

*/
void train_network(network &net, int num_epochs, training_data &data)
{
    // prime the training
    double loss = net.progress_epoch(data.inputs[0], data.labels[0]);

    print("Initial Loss Val.: " + to_string(loss));

    int current_epoch_num = 0;
    int pass_num = 0;
    double recent_loss_sum = 0;
    int recent_loss_count = 0;

    while (current_epoch_num < num_epochs)
    {
        double loss_sum = 0;
        int batch_num = 1;
        while (batch_num < length(data.inputs))
        {
            if (batch_num == length(data.inputs) - 1)
            {

                loss = net.progress_epoch(data.inputs[batch_num], data.labels[batch_num]);
                pass_num++;
                recent_loss_sum += loss;
                recent_loss_count++;
                if (pass_num % 1000 == 0)
                {
                    print("Pass " + to_string(pass_num) + " | Avg Loss (last 1000): " + to_string(recent_loss_sum / recent_loss_count));
                    recent_loss_sum = 0;
                    recent_loss_count = 0;
                }
                print("Final Epoch Loss Val.: " + to_string(loss));
                print("Reached End of Training Data!");
                break;
            }
            loss = net.progress_epoch(data.inputs[batch_num], data.labels[batch_num]);
            pass_num++;
            recent_loss_sum += loss;
            recent_loss_count++;
            if (pass_num % 1000 == 0)
            {
                print("Pass " + to_string(pass_num) + " | Avg Loss (last 1000): " + to_string(recent_loss_sum / recent_loss_count));
                recent_loss_sum = 0;
                recent_loss_count = 0;
            }
            loss_sum += loss;
            if (batch_num % 100 == 0)
                print("Batch " + to_string(batch_num + 1) + " | Loss Val.: " + to_string(loss));
            batch_num++;
        }
        write_line("Epoch " + to_string(current_epoch_num) + " | Avg. Loss: " + to_string(loss_sum / batch_num));
        current_epoch_num++;
    }
}

/*
function evaluate_network

runs predict on all test samples and prints accuracy

    @param net - trained or loaded network
    @param data - parsed mnist data with test set

*/
void evaluate_network(network &net, training_data &data)
{
    int correct = 0;
    int total = length(data.test_inputs);

    for (int i = 0; i < total; i++)
    {
        double confidence;
        int pred = net.predict(data.test_inputs[i], &confidence);

        if (pred == data.get_correct(data.test_labels[i]))
        {
            correct++;
        }

        if ((i + 1) % 1000 == 0)
        {
            print("Prediction: " + to_string(pred) + " | Confidence: " + to_string(confidence));
            write_line("Evaluated " + to_string(i + 1) + " / " + to_string(total) + " test samples...");
        }
    }

    write_line("Accuracy of model: " + to_string(correct) + " correct / " + to_string(total) + " input/label pairs (" + to_string((double)correct / total) + ")");
}

int main()
{
    training_data data;

    write_line("=========================================================");
    write_line("MNIST FFN in C++ from scratch - Shreeneel");
    write_line("=========================================================");
    write_line("1. Train");
    write_line("2. Load and evaluate");
    int choice = read_integer("Choice: ", 1, 2);

    string path = read_string("Enter the relative path of the training data folder (e.g. training_data): ");
    data = parse(path);

    if (choice == 1)
    {
        int num_epochs = read_integer("Number of epochs (passes through dataset): ");
        write_line("=========================================================");
        write_line("Starting...");
        write_line("=========================================================");
        int num_layers = read_integer("No. of hidden layers: ");
        int num_neurons_per_layer = read_integer("No. of neurons per hidden layer: ");
        double learning_rate = read_double("Learning Rate per Epoch: ");

        write_line("Initialising...");
        for (int i = 1; i < num_layers; i++)
            write_line("Adding hidden layer" + to_string(i + 1));
        network this_network(num_layers, num_neurons_per_layer, learning_rate);
        train_network(this_network, num_epochs, data);

        write_line("Training Complete...");
        string model_id = read_string("Enter a unique name for the model: ");
        string save_path = model_id;
        save(this_network, save_path);
        write_line("Model saved to " + save_path);
        write_line("=========================================================");
        write_line("Evaluation");
        evaluate_network(this_network, data);
    }
    else
    {
        while (true)
        {
            try
            {
                string model_id = read_string("Model path (e.g. models/3h_16n_2epochs.model): ");
                network this_network = load(model_id);
                write_line("=========================================================");
                write_line("Evaluation");
                evaluate_network(this_network, data);
                break;
            }
            catch (const char *e)
            {
                write_line("Error: Could not load model, maybe check file name?");
            }
        }
    }
}
