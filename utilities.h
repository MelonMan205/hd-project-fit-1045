#ifndef UTILITIES_H
#define UTILITIES_H

#include <string>
using std::string;

/*
function read_string

reads a string from the user after showing prompt

    @param prompt - message to show user

    @returns input - string entered

*/
string read_string(string prompt);

/*
function read_integer

reads a whole number from the user keeps asking until valid

    @param prompt - message to show user

    @returns value - integer entered

*/
int read_integer(string prompt);

/*
function read_integer

reads a whole number within min and max keeps asking until valid

    @param prompt - message to show user
    @param min - minimum allowed value
    @param max - maximum allowed value

    @returns value - integer entered

*/
int read_integer(string prompt, int min, int max);

/*
function read_double

reads a numerical value from the user keeps asking until valid

    @param prompt - message to show user

    @returns value - double entered

*/
double read_double(string prompt);

/*
function read_boolean

reads y or N from the user keeps asking until valid

    @param prompt - message to show user

    @returns choice - bool entered

*/
bool read_boolean(string prompt);

#endif
