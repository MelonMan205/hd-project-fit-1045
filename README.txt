Digit Classification Feed Forward Neural Network from Scratch in C++ - Shreeneel


You can find the executable in exec/project.exe, or can compile the project again with the following compile command:

clang++ project.cpp utilities.cpp -lSplashkit -Wall -o exec/project.exe -fopenmp=libgomp

(note the openmp library addition, binded to libgomp)

The models I have trained are available in the models/ folder.

Please enter relative paths in the fields which ask for names (model name, etc)

Training data can be downloaded using the MNIST database using this kaggle link:

https://www.kaggle.com/datasets/hojjatk/mnist-dataset?resource=download

The best model trained to date is the 3h_16n_2epochs.model
