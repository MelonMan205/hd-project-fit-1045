#ifndef PARSER_HPP
#define PARSER_HPP

#include <fstream>
#include "splashkit.h"
#include "splashkit-arrays.h"

// handle the training data
struct training_data
{
    dynamic_array<dynamic_array<double>> inputs;
    dynamic_array<dynamic_array<double>> labels;

    dynamic_array<dynamic_array<double>> test_inputs;
    dynamic_array<dynamic_array<double>> test_labels;

    /*
    function get_correct

    finds which digit index is set to 1 in a one hot label vector

        @param label_vector - one hot label vector

        @returns index - digit index or -1 if none found

    */
    int get_correct(dynamic_array<double> label_vector)
    {
        for (int i = 0; i < length(label_vector); i++)
        {
            if (label_vector[i] == 1.0)
            {
                return i;
            }
        }
        return -1;
    }
};

/*
function read_integer_from_bytes

reads a big endian 32 bit integer from binary file stream

    @param file - open fstream in binary mode

    @returns value - integer read from four bytes

*/
int32_t read_integer_from_bytes(std::fstream &file)
{
    // initialise the buffer
    unsigned char bytes[4];

    file.read((char *)bytes, 4);

    return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | (bytes[3]);
}

/*
function parse

loads mnist train and test images and labels from idx files in data folder

    @param data_path - relative path to folder with idx ubyte files

    @returns data - struct with normalised inputs and one hot labels

*/
training_data parse(string data_path)
{
    std::fstream train((data_path + "/train-images.idx3-ubyte"), std::ios::in | std::ios::binary);
    std::fstream labels((data_path + "/train-labels.idx1-ubyte"), std::ios::in | std::ios::binary);

    std::fstream test((data_path + "/t10k-images.idx3-ubyte"), std::ios::in | std::ios::binary);
    std::fstream test_labels((data_path + "/t10k-labels.idx1-ubyte"), std::ios::in | std::ios::binary);

    read_integer_from_bytes(train);
    int32_t num_images = read_integer_from_bytes(train);
    read_integer_from_bytes(train);
    read_integer_from_bytes(train);

    dynamic_array<dynamic_array<double>> training_data_inputs;
    for (int32_t i = 0; i < num_images; i++)
    {
        dynamic_array<double> input;
        for (int j = 0; j < 784; j++)
        {
            unsigned char pixel;
            train.read((char *)&pixel, 1);
            double normalised = pixel / 255.0;
            add(input, normalised);
        }

        add(training_data_inputs, input);
    }

    // labels
    read_integer_from_bytes(labels);
    int32_t num_labels = read_integer_from_bytes(labels);
    dynamic_array<dynamic_array<double>> training_data_labels;

    for (int32_t i = 0; i < num_labels; i++)
    {
        dynamic_array<double> label_vector;

        unsigned char val;
        labels.read((char *)&val, 1);

        int8_t num = (int8_t)val;

        for (int8_t j = 0; j < 10; j++)
        {
            (j == num) ? add(label_vector, 1.0) : add(label_vector, 0.0);
        }

        add(training_data_labels, label_vector);
    }

    // testing data
    read_integer_from_bytes(test);
    int32_t num_images_test = read_integer_from_bytes(test);
    read_integer_from_bytes(test);
    read_integer_from_bytes(test);

    dynamic_array<dynamic_array<double>> testing_data_inputs;
    for (int32_t i = 0; i < num_images_test; i++)
    {
        dynamic_array<double> input;
        for (int j = 0; j < 784; j++)
        {
            unsigned char pixel;
            test.read((char *)&pixel, 1);
            double normalised = pixel / 255.0;
            add(input, normalised);
        }

        add(testing_data_inputs, input);
    }

    // labels
    read_integer_from_bytes(test_labels);
    int32_t num_test_labels = read_integer_from_bytes(test_labels);
    dynamic_array<dynamic_array<double>> testing_data_labels;

    for (int32_t i = 0; i < num_test_labels; i++)
    {
        dynamic_array<double> label_vector;

        unsigned char val;
        test_labels.read((char *)&val, 1);

        int8_t num = (int8_t)val;

        for (int8_t j = 0; j < 10; j++)
        {
            (j == num) ? add(label_vector, 1.0) : add(label_vector, 0.0);
        }

        add(testing_data_labels, label_vector);
    }

    train.close();
    test.close();
    labels.close();
    test_labels.close();

    training_data data;
    data.inputs = training_data_inputs;
    data.labels = training_data_labels;
    data.test_inputs = testing_data_inputs;
    data.test_labels = testing_data_labels;

    return data;
}

#endif
