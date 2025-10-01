#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <vector>
#include <span>

class Matrix
{
private:
    size_t _rows;
    const size_t _cols;
    std::vector<double> _flatMatrix;

public:
    Matrix(size_t rows, size_t cols, double initValue);

    size_t rows() const;
    size_t cols() const;

    std::span<double> operator[](size_t row);
    std::span<const double> operator[](size_t row) const;
};

#endif