#include "comm.hpp"
#include "grid.hpp"

#include <mpi.h>
#include <cstdio>
#include <cstdlib>

namespace comm {

namespace {
int g_rank = 0, g_size = 1, g_provided = -1;
MPI_Comm g_cart = MPI_COMM_NULL;
int nb_left = MPI_PROC_NULL, nb_right = MPI_PROC_NULL;
int nb_down = MPI_PROC_NULL, nb_up = MPI_PROC_NULL;
std::vector<double> sd, su, rd, ru;
}

void init(int* argc, char*** argv) {
#ifdef _OPENMP
    MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &g_provided);
#else
    MPI_Init(argc, argv);
#endif
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
#ifdef _OPENMP
    if (g_provided < MPI_THREAD_FUNNELED) abort("MPI_THREAD_FUNNELED is required");
#endif
}

void finalize() {
    if (g_cart != MPI_COMM_NULL) MPI_Comm_free(&g_cart);
    MPI_Finalize();
}

void abort(const std::string& msg) {
    if (g_rank == 0) std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    MPI_Abort(MPI_COMM_WORLD, 2);
    std::exit(2);
}

bool is_mpi() { return true; }
int rank() { return g_rank; }
int size() { return g_size; }
int thread_level() { return g_provided; }

std::string host() {
    char name[MPI_MAX_PROCESSOR_NAME];
    int len = 0;
    MPI_Get_processor_name(name, &len);
    return std::string(name, len);
}

std::string library_version() {
    char v[MPI_MAX_LIBRARY_VERSION_STRING];
    int len = 0;
    MPI_Get_library_version(v, &len);
    std::string s(v, len);
    for (size_t k = 0; k < s.size(); ++k) if (s[k] == '\n' || s[k] == '\r') s[k] = ' ';
    return s;
}

double wtime() { return MPI_Wtime(); }
void barrier() { MPI_Barrier(MPI_COMM_WORLD); }

void allreduce_sum(double* v, int n) {
    MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

double allreduce_max(double v) {
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return v;
}

void setup_topology(Grid& g) {
    int dims[2] = {g.px, g.py}, periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &g_cart);
    int crank;
    MPI_Comm_rank(g_cart, &crank);
    MPI_Cart_coords(g_cart, crank, 2, coords);
    g.cx = coords[0]; g.cy = coords[1];
    MPI_Cart_shift(g_cart, 0, 1, &nb_left, &nb_right);
    MPI_Cart_shift(g_cart, 1, 1, &nb_down, &nb_up);
}

void halo_exchange(const Grid& g, std::vector<double>& u) {
    MPI_Request req[8];
    int nr = 0;
    const int nx = g.nx, ny = g.ny;
    sd.resize(nx); su.resize(nx); rd.resize(nx); ru.resize(nx);

    MPI_Irecv(&u[g.id(0, 1)],      ny, MPI_DOUBLE, nb_left,  10, g_cart, &req[nr++]);
    MPI_Irecv(&u[g.id(nx + 1, 1)], ny, MPI_DOUBLE, nb_right, 11, g_cart, &req[nr++]);

    MPI_Irecv(rd.data(), nx, MPI_DOUBLE, nb_down, 12, g_cart, &req[nr++]);
    MPI_Irecv(ru.data(), nx, MPI_DOUBLE, nb_up,   13, g_cart, &req[nr++]);
    for (int i = 1; i <= nx; ++i) { sd[i - 1] = u[g.id(i, 1)]; su[i - 1] = u[g.id(i, ny)]; }
    MPI_Isend(&u[g.id(1, 1)],  ny, MPI_DOUBLE, nb_left,  11, g_cart, &req[nr++]);
    MPI_Isend(&u[g.id(nx, 1)], ny, MPI_DOUBLE, nb_right, 10, g_cart, &req[nr++]);
    MPI_Isend(sd.data(), nx, MPI_DOUBLE, nb_down, 13, g_cart, &req[nr++]);
    MPI_Isend(su.data(), nx, MPI_DOUBLE, nb_up,   12, g_cart, &req[nr++]);
    MPI_Waitall(nr, req, MPI_STATUSES_IGNORE);
    if (nb_down != MPI_PROC_NULL) for (int i = 1; i <= nx; ++i) u[g.id(i, 0)] = rd[i - 1];
    if (nb_up   != MPI_PROC_NULL) for (int i = 1; i <= nx; ++i) u[g.id(i, ny + 1)] = ru[i - 1];
}

void gather_interior(const Grid& g, const std::vector<double>& u, std::vector<double>& full) {
    const int nx = g.nx, ny = g.ny;
    std::vector<double> loc((size_t)nx * ny);
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) loc[(size_t)(i - 1) * ny + (j - 1)] = u[g.id(i, j)];

    int meta[4] = {g.gi0, g.gj0, nx, ny};
    std::vector<int> metas(g_rank == 0 ? 4 * g_size : 0);
    MPI_Gather(meta, 4, MPI_INT, metas.data(), 4, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<int> counts, displs;
    std::vector<double> all;
    if (g_rank == 0) {
        counts.resize(g_size); displs.resize(g_size);
        int off = 0;
        for (int rk = 0; rk < g_size; ++rk) {
            counts[rk] = metas[4 * rk + 2] * metas[4 * rk + 3];
            displs[rk] = off; off += counts[rk];
        }
        all.resize(off);
    }
    MPI_Gatherv(loc.data(), nx * ny, MPI_DOUBLE, all.data(), counts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (g_rank != 0) return;
    for (int rk = 0; rk < g_size; ++rk) {
        const int i0 = metas[4 * rk], j0 = metas[4 * rk + 1];
        const int lx = metas[4 * rk + 2], ly = metas[4 * rk + 3];
        for (int i = 0; i < lx; ++i)
            for (int j = 0; j < ly; ++j)
                full[(size_t)(i0 + i) * (g.N + 1) + (j0 + j)] = all[displs[rk] + (size_t)i * ly + j];
    }
}

}
