#include "comm.hpp"
#include "grid.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace comm {

void init(int*, char***) {}
void finalize() {}

void abort(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::exit(2);
}

bool is_mpi() { return false; }
int rank() { return 0; }
int size() { return 1; }
int thread_level() { return -1; }

std::string host() {
    const char* h = std::getenv("HOSTNAME");
    if (!h) h = std::getenv("COMPUTERNAME");
    return h ? h : "unknown";
}

std::string library_version() { return "none"; }

double wtime() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

void barrier() {}
void allreduce_sum(double*, int) {}
double allreduce_max(double v) { return v; }

void setup_topology(Grid& g) { g.cx = g.cy = 0; }

void halo_exchange(const Grid&, std::vector<double>&) {}

void gather_interior(const Grid& g, const std::vector<double>& u, std::vector<double>& full) {
    for (int i = 1; i <= g.nx; ++i)
        for (int j = 1; j <= g.ny; ++j)
            full[(size_t)(g.gi0 + i - 1) * (g.N + 1) + (g.gj0 + j - 1)] = u[g.id(i, j)];
}

}
