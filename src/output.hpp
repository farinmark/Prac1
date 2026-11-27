#pragma once
#include <string>
#include <vector>

#include "grid.hpp"
#include "params.hpp"
#include "pcg.hpp"

const char* code_name();

void print_report(const Grid& g, const Problem& pb, const Params& P, const Result& res);

void append_csv(const std::string& path, const Grid& g, const Params& P, const Result& res);

void write_history(const std::string& path, const std::vector<double>& hist);

void save_solution(const std::string& path, const Grid& g, const std::vector<double>& w);
