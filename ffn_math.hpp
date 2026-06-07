#ifndef FFN_MATH_HPP
#define FFN_MATH_HPP

#include "splashkit.h"
#include "splashkit-arrays.h"

// math helper functions and constants
const double MAX_RAND_SCALE = 100000000;

/*
function dot_product

returns the dot product between two vectors

    @param m1 - dynamic_array<T> vector 1
    @param m2 - dynamic_array<T> vector 2

    @returns dot - dot product double

*/
template <typename T>
double dot_product(dynamic_array<T> &m1, dynamic_array<T> &m2)
{
    if (length(m1) != length(m2))
    {
        throw "Lengths of vectors must be same!";
    }

    double dot = 0;
#pragma omp parallel for reduction(+ : dot)
    for (int i = 0; i < length(m1); i++)
    {
        dot += m1[i] * m2[i];
    }

    return dot;
}

/*
function sample_xav

samples a random weight from xavier range

    @param lower - lower bound double
    @param upper - upper bound double

    @returns sample - random double in range

*/
double sample_xav(double lower, double upper)
{
    return (lower + (upper - lower) * (rnd(0, upper * MAX_RAND_SCALE) / (upper * MAX_RAND_SCALE)));
}

#endif
