#pragma once
#include <cmath>
#include <vector>

#include "decomp.hpp"

struct Grid {
    int M, N;
    double h1, h2, ih1, ih2;
    double eps;
    Decomp dec;
    int px, py, cx, cy;
    int nx, ny, gi0, gj0;
    int stride;
    inline int id(int i, int j) const { return i * stride + j; }
    size_t local_size() const { return (size_t)(nx + 2) * (ny + 2); }
};

struct Problem {
    std::vector<double> Q, dinv, b;
    double area_sum;
    long mixed_cells;
};

inline double v0(double x, double y) { return std::sin(x + y); }

Grid make_grid(int M, int N);

void assemble(const Grid& g, Problem& pb);
