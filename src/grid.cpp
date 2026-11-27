#include "grid.hpp"
#include "comm.hpp"
#include "geometry.hpp"

#include <algorithm>

Grid make_grid(int M, int N) {
    Grid g;
    g.M = M; g.N = N;
    g.h1 = 10.0 / M; g.h2 = 6.0 / N;
    g.ih1 = 1.0 / (g.h1 * g.h1); g.ih2 = 1.0 / (g.h2 * g.h2);
    const double h = std::max(g.h1, g.h2);
    g.eps = h * h;
    const int NXg = M - 1, NYg = N - 1;
    g.dec = choose_decomp(comm::size(), NXg, NYg);
    g.px = g.dec.px; g.py = g.dec.py;
    if (g.px * g.py != comm::size()) comm::abort("cannot decompose grid for this number of processes");
    comm::setup_topology(g);
    g.nx = block_size(NXg, g.px, g.cx);
    g.ny = block_size(NYg, g.py, g.cy);
    g.gi0 = 1 + block_start(NXg, g.px, g.cx);
    g.gj0 = 1 + block_start(NYg, g.py, g.cy);
    g.stride = g.ny + 2;
    return g;
}

void assemble(const Grid& g, Problem& pb) {
    const size_t L = g.local_size();
    pb.Q.assign(L, 0.0); pb.dinv.assign(L, 0.0); pb.b.assign(L, 0.0);
    double* Q = pb.Q.data(); double* Di = pb.dinv.data(); double* B = pb.b.data();

    const double h1 = g.h1, h2 = g.h2, cell = h1 * h2;
    const double qfict = 1.0 / (g.eps * g.eps);
    const double dlap = 2.0 * g.ih1 + 2.0 * g.ih2;
    double area = 0.0;
    long mixed = 0;
#pragma omp parallel for reduction(+:area,mixed) schedule(static)
    for (int i = 1; i <= g.nx; ++i) {
        const int gi = g.gi0 + i - 1;
        const double x = -5.0 + gi * h1;
        for (int j = 1; j <= g.ny; ++j) {
            const int gj = g.gj0 + j - 1;
            const double y = -3.0 + gj * h2;
            const double S = geom::cell_area(x - 0.5 * h1, x + 0.5 * h1, y - 0.5 * h2, y + 0.5 * h2);
            area += S;
            if (S > 0.0 && S < cell * (1.0 - 1e-12)) ++mixed;
            const double Qij = (cell - S) / cell * qfict;
            const double Fij = S / cell;
            double bij = Fij + Qij * v0(x, y);

            if (gi == 1)       bij += g.ih1 * v0(-5.0, y);
            if (gi == g.M - 1) bij += g.ih1 * v0( 5.0, y);
            if (gj == 1)       bij += g.ih2 * v0(x, -3.0);
            if (gj == g.N - 1) bij += g.ih2 * v0(x,  3.0);
            const int k = g.id(i, j);
            Q[k] = Qij;
            Di[k] = 1.0 / (dlap + Qij);
            B[k] = bij;
        }
    }
    double s[2] = {area, (double)mixed};
    comm::allreduce_sum(s, 2);
    pb.area_sum = s[0];
    pb.mixed_cells = (long)(s[1] + 0.5);
}
