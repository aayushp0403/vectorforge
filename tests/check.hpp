#pragma once

#include <cstdlib>
#include <iostream>

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::cerr << "FAILED line " << __LINE__ << ": " #cond << "\n"; \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)