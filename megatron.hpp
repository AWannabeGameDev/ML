#ifndef MEGATRON_HPP
#define MEGATRON_HPP

#include <functional>

#include "multitron.hpp"

using Activation = std::function<double(double)>;

class Megatron
{
private:
    using _VectorActivation = std::function<std::span<const double>(std::vector<double>)>;

    class _TronData
    {
    public:
        std::vector<double> unactiveOutput;
        std::vector<double> output;
        std::vector<double> delLNs;
        Matrix delLWs;

        _TronData(size_t inputs, size_t outputs);
    };

    std::vector<Multitron> _trons {};

    Activation _activation;
    Activation _dvActivation;

    void _setupTronData(std::vector<_TronData>& tronData, size_t inputSize) const;
    void _activate(std::span<double> output) const;
    void _forwardOutputs(std::vector<_TronData>& tronDatas, std::span<const double> input) const;
    void _computeOutDelLNs(std::vector<_TronData>& tronDatas, std::span<const double> expected) const;
    void _computeOtherDelLNs(std::vector<_TronData>& tronDatas, size_t tronIdx) const;
    void _computeDelLNs(std::vector<_TronData>& tronDatas, std::span<const double> expected) const;
    double _computeDelLWs(std::vector<_TronData>& tronDatas, size_t tronIdx, size_t batchCount) const;
    double _computeAllDelLWs(std::vector<_TronData>& tronDatas, size_t batchCount) const;
    void _updateWeightsAndReset(std::vector<_TronData>& tronDatas, double learningRate);

public:
    Megatron(size_t inputs, std::span<const size_t> tronSizes, const Activation& activation, const Activation& dvActivation);

    std::vector<double> compute(std::span<const double> inputVector) const;
    void train(const Matrix& inputs, const Matrix& outputs, double learningRate, double gradientThreshold);
};

#endif