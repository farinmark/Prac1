#pragma once
#include <string>

struct Params {
    int M = 80, N = 80;
    double delta = 1e-8;
    long maxit = 1000000;
    int repeat = 1;
    int hist_every = 1;
    bool restart = false;
    bool selftest = false;
    std::string save, csv, history, tag, log;
};

Params parse_args(int argc, char** argv);
