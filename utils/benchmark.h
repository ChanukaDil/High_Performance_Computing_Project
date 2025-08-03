

#pragma once
#include <chrono>
#include <iostream>
#define START_TIMER auto start = std::chrono::high_resolution_clock::now();
#define END_TIMER(MSG) auto end = std::chrono::high_resolution_clock::now(); \
    std::cout << MSG << ": " \
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() \
              << " ms" << std::endl;
