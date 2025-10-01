#include <iostream>
#include <vector>
#include <cmath>
#include <functional>
#include <iomanip>

#include "megatron.hpp" 
#include "matrix.hpp"   

int main()
{
    Activation sigmoid = [](double z) {
        return 1.0 / (1.0 + std::exp(-z));
    };

    Activation dvSigmoid = [&sigmoid](double z) {
        double sig_z = sigmoid(z);
        return sig_z * (1.0 - sig_z);
    };

    Activation relu = [](double z)
    {
        return z < 0 ? 0 : z;
    };

    Activation dvRelu = [](double z)
    {
        return z <= 0 ? 0 : 1;
    };

    Matrix inputs(4, 2, 0);
    inputs[0][0] = 0; inputs[0][1] = 0;
    inputs[1][0] = 0; inputs[1][1] = 1;
    inputs[2][0] = 1; inputs[2][1] = 0;
    inputs[3][0] = 1; inputs[3][1] = 1;

    Matrix outputs(4, 1, 0);
    outputs[0][0] = 0;
    outputs[1][0] = 1;
    outputs[2][0] = 1;
    outputs[3][0] = 0;

    const size_t inputDim = 2;
    const std::vector<size_t> tronSizes = {2, 1};
    
    Megatron nn(inputDim, tronSizes, sigmoid, dvSigmoid);

    const double learningRate = 0.1;
    const double gradientThreshold = 0.001;

    std::cout << "Training Megatron on the XOR problem..." << std::endl;
    nn.train(inputs, outputs, learningRate, gradientThreshold);
    std::cout << "Training complete." << std::endl;

    std::cout << "\n--- Testing Results ---" << std::endl;
    std::cout << std::fixed << std::setprecision(5);

    for (size_t i = 0; i < inputs.rows(); ++i)
    {
        auto prediction = nn.compute(inputs[i]);
        std::cout << "Input: [" << inputs[i][0] << ", " << inputs[i][1] << "]"
                  << " -> Expected: " << outputs[i][0]
                  << " | Got: " << prediction[0] << std::endl;
    }

    return 0;
}