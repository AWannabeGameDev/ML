#include <cmath>

#include "megatron.hpp"

Megatron::Megatron(size_t inputs, std::span<const size_t> tronSizes, const Activation& activation, const Activation& dvActivation):
    _activation {activation}, _dvActivation {dvActivation}
{
    _trons.reserve(tronSizes.size());

    size_t prevTronSize {inputs};

    for(size_t currentTronSize: tronSizes)
    {
        _trons.emplace_back(prevTronSize, currentTronSize);
        prevTronSize = currentTronSize;
    }
}

std::vector<double> Megatron::compute(std::span<const double> inputVector) const
{
    std::vector<double> output {inputVector.begin(), inputVector.end()};

    for(const Multitron& tron: _trons)
    {
        output = tron.compute(output);
        _activate(output);
    }

    return output;
}

Megatron::_TronData::_TronData(size_t inputs, size_t outputs):
    unactiveOutput (outputs, 0), output (outputs, 0), delLNs (outputs, 0), 
    delLWs {outputs, inputs + 1, 0}
{}

void Megatron::_setupTronData(std::vector<_TronData>& tronData, size_t inputSize) const
{
    tronData.reserve(_trons.size() + 1);
    
    tronData.emplace_back(0, inputSize);

    for(size_t tronIdx {0}; tronIdx < _trons.size(); tronIdx++)
    {
        tronData.emplace_back(_trons[tronIdx].inputDim, _trons[tronIdx].outputDim);
    }
}

void Megatron::_activate(std::span<double> output) const
{
    for(double& outputNumber: output)
    {
        outputNumber = _activation(outputNumber);
    }
}

void Megatron::_forwardOutputs(std::vector<_TronData>& tronDatas, std::span<const double> input) const
{
    tronDatas[0].output = std::vector<double> {input.begin(), input.end()};

    for(size_t tronIdx {0}; tronIdx < _trons.size(); tronIdx++)
    {
        tronDatas[tronIdx + 1].output = tronDatas[tronIdx + 1].unactiveOutput = _trons[tronIdx].compute(tronDatas[(tronIdx + 1) - 1].output);
        _activate(tronDatas[tronIdx + 1].output);
    }
}

void Megatron::_computeOutDelLNs(std::vector<_TronData>& tronDatas, std::span<const double> expected) const
{
    auto outTronData {tronDatas.end() - 1};
    auto outTron {_trons.end() - 1};

    for(size_t neuronIdx {0}; neuronIdx < outTron->outputDim; neuronIdx++)
    {
        outTronData->delLNs[neuronIdx] = outTronData->output[neuronIdx] - expected[neuronIdx];
    }
}

void Megatron::_computeOtherDelLNs(std::vector<_TronData>& tronDatas, size_t tronIdx) const
{
    auto tronData {tronDatas.begin() + 1 + tronIdx};
    auto tron {_trons.begin() + tronIdx};

    for(size_t neuronIdx {0}; neuronIdx < tron->outputDim; neuronIdx++)
    {
        double neuronGradient {0};

        // sum up intermediate dependencies on the neurons in the next layer, according to the chain rule for partials
        for(size_t nextNeuronIdx {0}; nextNeuronIdx < (tron + 1)->outputDim; nextNeuronIdx++)
        {
            double delLNextN {(tronData + 1)->delLNs[nextNeuronIdx]};
            double delNextNNextZ {_dvActivation((tronData + 1)->unactiveOutput[nextNeuronIdx])};
            double delNextZThisN {(tron + 1)->_weights[nextNeuronIdx][neuronIdx + 1]}; // 1 added to neuronIdx to skip bias

            neuronGradient +=  delLNextN * delNextNNextZ * delNextZThisN;
        }

        tronData->delLNs[neuronIdx] = neuronGradient;
    }
}

double Megatron::_computeDelLWs(std::vector<_TronData>& tronDatas, size_t tronIdx, size_t batchCount) const
{
    auto tronData {tronDatas.begin() + 1 + tronIdx};
    auto tron {_trons.begin() + tronIdx};

    double lossGradientNormSquared {0};

    for(size_t neuronIdx {0}; neuronIdx < tron->outputDim; neuronIdx++)
    {
        // compute bias gradient separately
        double delLN {tronData->delLNs[neuronIdx]};
        double delNZ {_dvActivation(tronData->unactiveOutput[neuronIdx])};
        double delZBias {1};
        double delLBias {delLN * delNZ * delZBias / batchCount};

        tronData->delLWs[neuronIdx][0] += delLBias;
        lossGradientNormSquared += delLBias * delLBias;

        for(size_t weightIdx {1}; weightIdx < tron->inputDim + 1; weightIdx++)
        {
            double delZW {(tronData - 1)->output[weightIdx - 1]};

            double delLW = delLN * delNZ * delZW / batchCount;
            tronData->delLWs[neuronIdx][weightIdx] += delLW;
            lossGradientNormSquared += delLW * delLW;
        }
    }

    return lossGradientNormSquared;
}

void Megatron::_computeDelLNs(std::vector<_TronData>& tronDatas, std::span<const double> expected) const
{
    _computeOutDelLNs(tronDatas, expected);

    for(long long tronIdx {_trons.size() - 2}; tronIdx >= 0; tronIdx--)
    {
        _computeOtherDelLNs(tronDatas, tronIdx);
    }
}

double Megatron::_computeAllDelLWs(std::vector<_TronData>& tronDatas, size_t batchCount) const
{
    double lossGradientNormSquared {0};

    for(long long tronIdx {_trons.size() - 1}; tronIdx >= 0; tronIdx--)
    {
        lossGradientNormSquared += _computeDelLWs(tronDatas, tronIdx, batchCount);
    }

    return lossGradientNormSquared;
}

void Megatron::_updateWeightsAndReset(std::vector<_TronData>& tronDatas, double learningRate)
{
    for(size_t tronIdx {0}; tronIdx < _trons.size(); tronIdx++)
    {
        for(size_t neuronIdx {0}; neuronIdx < _trons[tronIdx].outputDim; neuronIdx++)
        {
            for(size_t weightIdx {0}; weightIdx < _trons[tronIdx].inputDim + 1; weightIdx++)
            {
                double delLW {tronDatas[tronIdx + 1].delLWs[neuronIdx][weightIdx]};
                _trons[tronIdx]._weights[neuronIdx][weightIdx] -= learningRate * delLW;

                tronDatas[tronIdx + 1].delLWs[neuronIdx][weightIdx] = 0;
            }
        }
    }
}

void Megatron::train(const Matrix& inputs, const Matrix& outputs, double learningRate, double gradientThreshold)
{
    std::vector<_TronData> tronDatas {};
    _setupTronData(tronDatas, inputs.cols());

    for(size_t epochs {0}; epochs < 10000; epochs++)  
    {
        double gradientNorm {0};

        for(size_t dataIdx {0}; dataIdx < inputs.rows(); dataIdx++)
        {
            _forwardOutputs(tronDatas, inputs[dataIdx]);
            _computeDelLNs(tronDatas, outputs[dataIdx]);
            gradientNorm += _computeAllDelLWs(tronDatas, inputs.rows());
        }

        gradientNorm = sqrt(gradientNorm);

        if(gradientNorm <= gradientThreshold)
        {
            break;
        }

        _updateWeightsAndReset(tronDatas, learningRate);
    }
}