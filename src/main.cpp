#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "comm.hpp"
#include "grid.hpp"
#include "output.hpp"
#include "params.hpp"
#include "pcg.hpp"
#include "selftest.hpp"

int main(int argc, char** argv) {
    comm::init(&argc, &argv);
    const Params P = parse_args(argc, argv);
    if (P.selftest) {
        const int geometry_rc = comm::rank() == 0 ? run_selftest() : 0;
        const Grid g = make_grid(P.M, P.N);
        const int halo_rc = check_halo(g);
        const int rc = int(comm::allreduce_max(std::max(geometry_rc, halo_rc)));
        comm::finalize();
        return rc;
    }
    const bool root = comm::rank() == 0;

    comm::barrier();
    const double T0 = comm::wtime();
    const Grid g = make_grid(P.M, P.N);
    Problem pb;
    assemble(g, pb);
    const double t_setup = comm::wtime() - T0;

    comm::barrier();
    const double T1 = comm::wtime();
    std::vector<double> w, hist;
    Result res;
    pcg_solve(g, pb, P, w, res, root && !P.history.empty() ? &hist : nullptr);
    const double t_solve = comm::wtime() - T1;

    res.relres_true = true_residual(g, pb, w);
    if (res.status == "CONVERGED" && !std::isfinite(res.relres_true)) {
        res.status = "NAN"; res.reason = "nan_in_solution";
    }
    const double t_total = comm::wtime() - T0;

    res.t_setup = comm::allreduce_max(t_setup);
    res.t_solve = comm::allreduce_max(t_solve);
    res.t_total = comm::allreduce_max(t_total);

    if (!P.save.empty()) save_solution(P.save, g, w);
    if (root) {
        print_report(g, pb, P, res);
        if (P.history == "-") {
            for (size_t j = 0; j < hist.size(); j += 6)
                std::printf("hist: %ld %.6e %.6e %.15e\n", (long)hist[j], hist[j+1], hist[j+2], hist[j+3]);
        } else if (!P.history.empty()) {
            write_history(P.history, hist);
        }
        if (!P.csv.empty()) append_csv(P.csv, g, P, res);
    }
    const int rc = res.status == "CONVERGED" ? 0 : 1;
    comm::finalize();
    return rc;
}
