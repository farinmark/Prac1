#include "output.hpp"
#include "comm.hpp"
#include "geometry.hpp"
#include "npy.hpp"

#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef BUILD_FLAGS
#define BUILD_FLAGS "unknown"
#endif
#ifndef GIT_REV
#define GIT_REV "unknown"
#endif

static int num_threads() {
#ifdef _OPENMP
    if (comm::is_mpi()) {
        int team_size = 1;
#pragma omp parallel
        {
#pragma omp master
            team_size = omp_get_num_threads();
        }
        return team_size;
    }
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static std::string env_or(const char* name, const char* def) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string(def);
}

const char* code_name() {
#ifdef _OPENMP
    return comm::is_mpi() ? "hybrid" : "omp";
#else
    return comm::is_mpi() ? "mpi" : "serial";
#endif
}

void print_report(const Grid& g, const Problem& pb, const Params& P, const Result& res) {
#ifdef _OPENMP
    const int omp_ver = _OPENMP;
#else
    const int omp_ver = 0;
#endif
    const int thr = num_threads(), np = comm::size();
    std::printf("code=%s M=%d N=%d threads=%d host=%s\n", code_name(), g.M, g.N, thr, comm::host().c_str());
    std::printf("build: rev=%s compiler=\"%s\" flags=\"%s\" openmp=%d\n",
                GIT_REV, __VERSION__, BUILD_FLAGS, omp_ver);
    std::printf("mpi_library: %s\n", comm::library_version().c_str());
    if (comm::is_mpi() && omp_ver) std::printf("mpi_thread_level: provided=%d (FUNNELED=1)\n", comm::thread_level());
    std::printf("host=%s ranks=%d threads_per_rank=%d total_workers=%d\n",
                comm::host().c_str(), np, thr, np * thr);
    std::printf("env: OMP_NUM_THREADS=%s OMP_PROC_BIND=%s OMP_PLACES=%s LSB_JOBID=%s\n",
                env_or("OMP_NUM_THREADS", "-").c_str(), env_or("OMP_PROC_BIND", "-").c_str(),
                env_or("OMP_PLACES", "-").c_str(), env_or("LSB_JOBID", "-").c_str());
    std::printf("grid: M=%d N=%d h1=%.6g h2=%.6g eps=h^2=%.6g Q_fict=%.6g unknowns=%ld\n",
                g.M, g.N, g.h1, g.h2, g.eps, 1.0 / (g.eps * g.eps), (long)(g.M - 1) * (g.N - 1));
    std::printf("decomp: %dx%d aspect_ok=%d ratio_nx/ny=[%.4f,%.4f]\n",
                g.px, g.py, (int)g.dec.aspect_ok, g.dec.ratio_min, g.dec.ratio_max);
    std::printf("geometry: sum_S(interior)=%.12f |D|=%.1f mixed_cells=%ld\n",
                pb.area_sum, geom::D_AREA, pb.mixed_cells);
    std::printf("stop: delta=%.3e status=%s reason=%s iters=%ld\n",
                P.delta, res.status.c_str(), res.reason.c_str(), res.iters);
    std::printf("norms: step_E=%.6e relres0=%.6e relres_final=%.6e relres_true=%.6e\n",
                res.step, res.relres0, res.relres, res.relres_true);
    std::printf("functional: J0=%.15e J_final=%.15e J_violations=%ld J_max_increase=%.3e restarts=%ld\n",
                res.J0, res.J, res.J_viol, res.J_max_incr, res.restarts);
    std::printf("time: setup=%.6f solve=%.6f total=%.6f (s, max over ranks)\n",
                res.t_setup, res.t_solve, res.t_total);
    if (!P.save.empty())
        std::printf("solution: %s shape=(%d,%d) index=[i(x)][j(y)]\n", P.save.c_str(), g.M + 1, g.N + 1);
    std::fflush(stdout);
}

void append_csv(const std::string& path, const Grid& g, const Params& P, const Result& res) {
    FILE* f = std::fopen(path.c_str(), "a+");
    if (!f) comm::abort("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    if (std::ftell(f) == 0)
        std::fprintf(f, "code,M,N,ranks,threads_per_rank,total_workers,px,py,aspect_ok,"
                        "iters,delta,step_E,relres_final,relres_true,J_final,J_violations,"
                        "t_setup,t_solve,t_total,repeat,status,stop_reason,tag,host,jobid,"
                        "solution,log\n");
    const int thr = num_threads(), np = comm::size();
    std::fprintf(f, "%s,%d,%d,%d,%d,%d,%d,%d,%d,%ld,%.3e,%.6e,%.6e,%.6e,%.15e,%ld,"
                    "%.6f,%.6f,%.6f,%d,%s,%s,%s,%s,%s,%s,%s\n",
                 code_name(), g.M, g.N, np, thr, np * thr, g.px, g.py, (int)g.dec.aspect_ok,
                 res.iters, P.delta, res.step, res.relres, res.relres_true, res.J, res.J_viol,
                 res.t_setup, res.t_solve, res.t_total, P.repeat, res.status.c_str(),
                 res.reason.c_str(), P.tag.c_str(), comm::host().c_str(),
                 env_or("LSB_JOBID", "-").c_str(), P.save.c_str(), P.log.c_str());
    if (std::ferror(f) || std::fclose(f) != 0) comm::abort("write failed: " + path);
}

void write_history(const std::string& path, const std::vector<double>& hist) {
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) comm::abort("cannot write " + path);
    std::fprintf(f, "k,step_E,relres,J,alpha,beta\n");
    for (size_t m = 0; m + 5 < hist.size(); m += 6)
        std::fprintf(f, "%ld,%.10e,%.10e,%.15e,%.10e,%.10e\n", (long)hist[m], hist[m + 1],
                     hist[m + 2], hist[m + 3], hist[m + 4], hist[m + 5]);
    if (std::ferror(f) || std::fclose(f) != 0) comm::abort("write failed: " + path);
}

void save_solution(const std::string& path, const Grid& g, const std::vector<double>& w) {
    const int M = g.M, N = g.N;
    std::vector<double> full;
    if (comm::rank() == 0) {
        full.assign((size_t)(M + 1) * (N + 1), 0.0);
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j)
                if (i == 0 || j == 0 || i == M || j == N)
                    full[(size_t)i * (N + 1) + j] = v0(-5.0 + i * g.h1, -3.0 + j * g.h2);
    }
    comm::gather_interior(g, w, full);
    if (comm::rank() == 0 && !npy::save2d(path, full.data(), M + 1, N + 1))
        comm::abort("cannot write " + path);
}
