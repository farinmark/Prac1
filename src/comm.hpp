#pragma once
#include <string>
#include <vector>

struct Grid;

namespace comm {

void init(int* argc, char*** argv);
void finalize();
[[noreturn]] void abort(const std::string& msg);

bool is_mpi();
int rank();
int size();
int thread_level();
std::string host();
std::string library_version();

double wtime();
void barrier();
void allreduce_sum(double* v, int n);
double allreduce_max(double v);

void setup_topology(Grid& g);

void halo_exchange(const Grid& g, std::vector<double>& u);

void gather_interior(const Grid& g, const std::vector<double>& u, std::vector<double>& full);

}
