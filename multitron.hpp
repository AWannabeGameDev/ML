#ifndef MULTITRON_HPP
#define MULTITRON_HPP

#include <span>

#include "matrix.hpp"

class Multitron
{
    friend class Megatron;

private:
    Matrix _weights;

    double _computeNeuron(std::span<const double> inputVector, size_t outNeuron) const;

public:
    const size_t inputDim;
    const size_t outputDim;

    Multitron(size_t inputs, size_t outputs);

    std::vector<double> compute(std::span<const double> inputVector) const;
    void train(const Matrix& inputs, const Matrix& outputs, double learningRate, double gradientThreshold);
};

#endif