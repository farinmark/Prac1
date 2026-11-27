#include "comm.hpp"
#include "grid.hpp"

#include "selftest.hpp"
#include "decomp.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

int run_selftest() {
    int fails = 0;

    const int grids[][2] = {{20, 20}, {40, 40}, {80, 80}, {400, 600}, {800, 1200}, {7, 13}};
    for (unsigned g = 0; g < sizeof(grids) / sizeof(grids[0]); ++g) {
        const int M = grids[g][0], N = grids[g][1];
        const double h1 = 10.0 / M, h2 = 6.0 / N;
        double s = 0.0;
        long mixed = 0;
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j) {
                const double x = -5.0 + i * h1, y = -3.0 + j * h2;
                const double a = geom::cell_area(std::max(-5.0, x - 0.5 * h1), std::min(5.0, x + 0.5 * h1),
                                                 std::max(-3.0, y - 0.5 * h2), std::min(3.0, y + 0.5 * h2));
                s += a;
                if (a > 0 && a < h1 * h2 * (1 - 1e-12)) ++mixed;
            }
        const double err = std::fabs(s - geom::D_AREA);
        const bool ok = err < 1e-9;
        fails += !ok;
        std::printf("selftest area M=%d N=%d sumS=%.15f |D|=%.1f err=%.2e mixed_cells=%ld %s\n",
                    M, N, s, geom::D_AREA, err, mixed, ok ? "OK" : "FAIL");
    }

    struct C { double x0, x1, y0, y1, expect; } cs[] = {
        { 1.0, 2.0, -0.5, 0.5, 1.0},
        { 4.5, 5.0,  2.0, 3.0, 0.0},
        {-0.5, 0.5,  0.5, 1.5, 0.75},
        { 4.0, 6.0, -1.0, 1.0, 1.0},
    };
    for (unsigned k = 0; k < sizeof(cs) / sizeof(cs[0]); ++k) {
        const double a = geom::cell_area(cs[k].x0, cs[k].x1, cs[k].y0, cs[k].y1);
        const bool ok = std::fabs(a - cs[k].expect) < 1e-12;
        fails += !ok;
        std::printf("selftest cell [%g,%g]x[%g,%g] S=%.15f expect=%.15f %s\n",
                    cs[k].x0, cs[k].x1, cs[k].y0, cs[k].y1, a, cs[k].expect, ok ? "OK" : "FAIL");
    }

    const int dec[][3] = {{80,80,1},{80,80,2},{80,80,4},{400,600,2},{400,600,4},{400,600,8},
                          {400,600,16},{800,1200,4},{800,1200,8},{800,1200,16},{800,1200,32}};
    for (unsigned k = 0; k < sizeof(dec) / sizeof(dec[0]); ++k) {
        const Decomp d = choose_decomp(dec[k][2], dec[k][0] - 1, dec[k][1] - 1);
        std::printf("selftest decomp M=%d N=%d P=%d -> %dx%d ratio=[%.3f,%.3f] aspect_ok=%d\n",
                    dec[k][0], dec[k][1], dec[k][2], d.px, d.py, d.ratio_min, d.ratio_max,
                    (int)d.aspect_ok);
    }
    std::printf("selftest %s\n", fails ? "FAILED" : "PASSED");
    return fails ? 1 : 0;
}

int check_halo(const Grid& g) {

    std::vector<double> data(g.local_size(), 0.0);
    const auto expected = [&](int i, int j) -> double {
        const int x = g.gi0 + i - 1, y = g.gj0 + j - 1;
        if (x == 0 || x == g.M || y == 0 || y == g.N) return 0.0;
        return double(x) * (g.N + 1) + y;
    };
    for (int i = 1; i <= g.nx; ++i)
        for (int j = 1; j <= g.ny; ++j) data[g.id(i,j)] = expected(i,j);
    comm::halo_exchange(g, data);
    double errors = 0;
    for (int i = 0; i <= g.nx + 1; ++i) {
        for (int j = 0; j <= g.ny + 1; ++j) {
            if ((i == 0 || i == g.nx+1) && (j == 0 || j == g.ny+1)) continue;
            if (data[g.id(i,j)] != expected(i,j)) ++errors;
        }
    }
    comm::allreduce_sum(&errors, 1);
    if (comm::rank() == 0) std::printf("selftest halo: errors=%.0f\n",errors);
    return errors != 0;
}
