#pragma once

#include <cstdlib>
#include <iostream>

inline void check(bool ok, const char* expression, int line) {
    if (!ok) {
        std::cerr << "FAILED line " << line << ": " << expression << "\n";
        std::exit(1);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)