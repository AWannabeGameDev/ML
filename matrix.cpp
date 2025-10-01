#include "matrix.hpp"

Matrix::Matrix(size_t rows, size_t cols, double initValue):
    _rows {rows}, _cols {cols},
    _flatMatrix (rows * cols, initValue)
{}

size_t Matrix::rows() const
{
    return _rows;
}

size_t Matrix::cols() const
{
    return _cols;
}

std::span<double> Matrix::operator[](size_t row)
{
    // if(row >= _rows)
    // {
    //     _rows *= 2;
    //     _flatMatrix.resize(_rows * _cols);
    // }

    return std::span<double> (&_flatMatrix[row * _cols], _cols);
}

std::span<const double> Matrix::operator[](size_t row) const
{
    // if(row >= _rows)
    // {
    //     _rows *= 2;
    //     _flatMatrix.resize(_rows * _cols);
    // }

    return std::span<const double> (&_flatMatrix[row * _cols], _cols);
}