#pragma once
#include <cstdio>
#include <cstring>
#include <string>

namespace npy {

inline bool little_endian() { const unsigned short x = 1; return *(const unsigned char*)&x == 1; }

inline bool save2d(const std::string& path, const double* data, long n0, long n1) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    char dict[128];
    std::snprintf(dict, sizeof(dict), "{'descr': '%sf8', 'fortran_order': False, 'shape': (%ld, %ld), }",
                  little_endian() ? "<" : ">", n0, n1);
    std::string hdr(dict);

    const size_t base = 10 + hdr.size() + 1;
    hdr.append((64 - base % 64) % 64, ' ');
    hdr.push_back('\n');
    const unsigned short hl = (unsigned short)hdr.size();
    const unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                   (unsigned char)(hl & 0xff), (unsigned char)(hl >> 8)};
    bool ok = std::fwrite(pre, 1, 10, f) == 10;
    ok = ok && std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    ok = ok && std::fwrite(data, sizeof(double), (size_t)(n0 * n1), f) == (size_t)(n0 * n1);
    return std::fclose(f) == 0 && ok;
}

}
