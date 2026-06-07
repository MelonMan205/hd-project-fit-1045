#include "utilities.h"
#include "splashkit.h"

// helper functions read_integer read_string read_double read_boolean
/*
function read_string

collects input after printing a given prompt

takes:
    @ string prompt

returns:
    string
*/
string read_string(string prompt)
{
    write(prompt);
    return read_line();
};

/*
function read_integer

validates if input from prompt is an integer keeps asking if not

takes:
    @ string prompt

returns:
    integer
*/
int read_integer(string prompt)
{
    string input = read_string(prompt);
    while (!is_integer(input))
    {
        write_line("The value you need to provide must be a whole number. Enter a whole number: ");
        input = read_string(prompt);
    }
    return to_integer(input);
};

/*
function read_integer

validates if input from prompt is an integer within min and max keeps asking if not

takes:
    @ string prompt
    @ int min
    @ int max

returns:
    integer
*/
int read_integer(string prompt, int min, int max)
{
    string input = read_string(prompt);
    int value;

    while (true)
    {

        if (!is_integer(input))
        {
            input = read_string("The value you need to provide must be a whole number and between " + to_string(min) + " and " + to_string(max) + ". Enter a whole number: ");
            continue;
        }
        try
        {
            value = to_integer(input);
        }
        catch (string exception)
        {
            continue;
        }

        if (value < min || value > max)
        {
            input = read_string("The value you need to provide must be a whole number and between " + to_string(min) + " and " + to_string(max) + ". Enter a whole number: ");
            continue;
        }

        break;
    }

    return to_integer(input);
};

/*
function read_double

validates if input from prompt is a double keeps asking if not

takes:
    @ string prompt

returns:
    double
*/
double read_double(string prompt)
{
    string input = read_string(prompt);
    while (!is_double(input))
    {
        write_line("The value you need to provide must be numerical. Enter a numerical value: ");
        input = read_string(prompt);
    }
    return to_double(input);
};

/*
function read_boolean

validates if input from prompt is y or N keeps asking if not

takes:
    @ string prompt

returns:
    bool
*/
bool read_boolean(string prompt)
{
    string input = read_string(prompt);

    while (true)
    {
        if (!(input == "y" || input == "N"))
        {
            input = read_string("Invalid option, must be one of y/N. Enter your choice: ");
            continue;
        }

        else
        {
            if (input == "y")
            {
                return true;
            }
            else if (input == "N")
            {
                return false;
            }
        }
    }

    return false;
};
