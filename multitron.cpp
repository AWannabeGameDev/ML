#include <cmath>
#include <random>

#include "multitron.hpp"

Multitron::Multitron(size_t inputs, size_t outputs):
    inputDim {inputs}, outputDim {outputs},
    _weights {outputs, inputs + 1, 0}
{
    std::mt19937_64 rng {123456};
    
    for(size_t row {0}; row < _weights.rows(); row++)
    {
        for(size_t col {0}; col < _weights.cols(); col++)
        {
            std::uniform_real_distribution<double> dist {-1, 1};
            _weights[row][col] = dist(rng);
        }
    }
}

double Multitron::_computeNeuron(std::span<const double> inputVector, size_t outNeuron) const
{
    double result {_weights[outNeuron][0]};

    for(size_t idx {0}; idx < inputVector.size(); idx++)
    {
        result += _weights[outNeuron][idx + 1] * inputVector[idx];
    }

    return result;
}

std::vector<double> Multitron::compute(std::span<const double> inputVector) const
{
    std::vector<double> result (_weights.rows(), 0);

    for(size_t neuronIdx {0}; neuronIdx < _weights.rows(); neuronIdx++)
    {
        result[neuronIdx] += _computeNeuron(inputVector, neuronIdx);
    }

    return result;
}

void Multitron::train(const Matrix& inputs, const Matrix& outputs, double learningRate, double gradientThreshold)
{
    size_t dataCount {inputs.rows()};

    Matrix gradientMatrix {_weights.rows(), _weights.cols(), 0};
    double gradientNorm {0};

    while(true)
    {
        for(size_t dataIdx {0}; dataIdx < dataCount; dataIdx++)
        {
            for(size_t neuronIdx {0}; neuronIdx < _weights.rows(); neuronIdx++)
            {
                double expected {outputs[dataIdx][neuronIdx]};
                double actual {_computeNeuron(inputs[dataIdx], neuronIdx)};

                double gradient {(actual - expected) / dataCount};
                gradientMatrix[neuronIdx][0] += gradient;

                gradientNorm += gradient * gradient;

                for(size_t inIdx {0}; inIdx < _weights.cols() - 1; inIdx++)
                {
                    gradient = (actual - expected) * inputs[dataIdx][inIdx] / dataCount;
                    gradientMatrix[neuronIdx][inIdx + 1] += gradient;

                    gradientNorm += gradient * gradient;
                }
            }
        }

        gradientNorm = sqrt(gradientNorm);

        if(gradientNorm <= gradientThreshold)
        {
            break;
        }

        for(size_t outIdx {0}; outIdx < _weights.rows(); outIdx++)
        {
            _weights[outIdx][0] -= learningRate * gradientMatrix[outIdx][0];
            gradientMatrix[outIdx][0] = 0;

            for(size_t inIdx {0}; inIdx < _weights.cols() - 1; inIdx++)
            {
                _weights[outIdx][inIdx + 1] -= learningRate * gradientMatrix[outIdx][inIdx + 1];
                gradientMatrix[outIdx][inIdx + 1] = 0;
            }
        }

        gradientNorm = 0;
    }
}