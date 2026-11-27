#include "params.hpp"
#include "comm.hpp"

#include <cstdio>
#include <cstdlib>

static void usage() {
    std::printf(
        "usage: poisson_<code> [options]\n"
        "  -M <int>  -N <int>      число интервалов по x и y (по умолчанию 80 80)\n"
        "  --delta <real>          порог остановки ||w^{k+1}-w^k||_E < delta (1e-8)\n"
        "  --maxit <int>           лимит итераций (1000000)\n"
        "  --save <file.npy>       сохранить решение на всей сетке (M+1)x(N+1)\n"
        "  --csv <file>            дописать строку с метриками запуска\n"
        "  --history <file.csv>    история итераций (k, step, relres, J)\n"
        "  --hist-every <int>      шаг записи истории (1)\n"
        "  --repeat <int>          номер повтора для CSV (0 = прогрев)\n"
        "  --tag <str>             метка запуска для CSV\n"
        "  --log <str>             путь к логу (только записывается в CSV)\n"
        "  --restart               перезапуск PCG при нарушении монотонности J\n"
        "  --selftest              проверить вычисление площадей и разбиения и выйти\n");
}

Params parse_args(int argc, char** argv) {
    Params p;
    for (int k = 1; k < argc; ++k) {
        const std::string a = argv[k];
        const bool has = k + 1 < argc;
        if (a == "-M" && has) p.M = std::atoi(argv[++k]);
        else if (a == "-N" && has) p.N = std::atoi(argv[++k]);
        else if (a == "--delta" && has) p.delta = std::atof(argv[++k]);
        else if (a == "--maxit" && has) p.maxit = std::atol(argv[++k]);
        else if (a == "--save" && has) p.save = argv[++k];
        else if (a == "--csv" && has) p.csv = argv[++k];
        else if (a == "--history") p.history = has && argv[k + 1][0] != '-' ? argv[++k] : "-";
        else if (a == "--hist-every" && has) p.hist_every = std::atoi(argv[++k]);
        else if (a == "--repeat" && has) p.repeat = std::atoi(argv[++k]);
        else if (a == "--tag" && has) p.tag = argv[++k];
        else if (a == "--log" && has) p.log = argv[++k];
        else if (a == "--restart") p.restart = true;
        else if (a == "--selftest") p.selftest = true;
        else if (a == "-h" || a == "--help") {
            if (comm::rank() == 0) usage();
            comm::finalize();
            std::exit(0);
        } else {
            if (comm::rank() == 0) usage();
            comm::abort("unknown option " + a);
        }
    }
    if (p.M < 2 || p.N < 2) comm::abort("M and N must be >= 2");
    if (p.hist_every < 1) p.hist_every = 1;
    return p;
}
