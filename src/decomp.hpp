#pragma once
#include <algorithm>
#include <cmath>

struct Decomp {
    int px, py;
    bool aspect_ok;
    double ratio_min, ratio_max;
};

inline int block_start(int n, int p, int k) { return k * (n / p) + std::min(k, n % p); }
inline int block_size (int n, int p, int k) { return n / p + (k < n % p ? 1 : 0); }

inline Decomp choose_decomp(int P, int nx, int ny) {
    Decomp best; best.px = 0; best.py = 0; best.aspect_ok = false;
    best.ratio_min = 0; best.ratio_max = 1e300;
    double best_score = 1e300;
    bool best_ok = false;
    for (int px = 1; px <= P; ++px) {
        if (P % px) continue;
        const int py = P / px;
        if (px > nx || py > ny) continue;
        const int ax_lo = nx / px, ax_hi = (nx + px - 1) / px;
        const int ay_lo = ny / py, ay_hi = (ny + py - 1) / py;
        const double rmin = double(ax_lo) / ay_hi;
        const double rmax = double(ax_hi) / ay_lo;
        const bool ok = rmin >= 0.5 && rmax <= 2.0;

        const double score = ok ? double(ax_hi + ay_hi)
                                : 1e9 * std::max(rmax / 2.0, 0.5 / rmin);
        if ((ok && !best_ok) || ((ok == best_ok) && score < best_score)) {
            best.px = px; best.py = py; best.aspect_ok = ok;
            best.ratio_min = rmin; best.ratio_max = rmax;
            best_score = score; best_ok = ok;
        }
    }
    return best;
}
