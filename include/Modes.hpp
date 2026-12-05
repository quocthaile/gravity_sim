#pragma once
#include <iostream>
#include <limits>

// Hiển thị menu và điều hướng đến chế độ được chọn.
inline void RunMode(
    void (*PerformanceBenchmark)(),
    void (*AccuracyBenchmark)(),
    void (*NormalSimulation)()
) {
    int choice;

    while (true) {
        std::cout << "1. Performance Benchmark\n";
        std::cout << "2. Accuracy Benchmark\n";
        std::cout << "3. Normal Simulation\n";
        std::cout << "Select mode: ";

        if (std::cin >> choice) {
            break;
        }

        // Xử lý trường hợp người dùng nhập ký tự không phải số.
        std::cin.clear();
        std::cin.ignore(
            std::numeric_limits<std::streamsize>::max(),
            '\n'
        );

        std::cout << "Invalid input. Please enter 1, 2 or 3.\n";
    }

    switch (choice) {
        case 1:
            PerformanceBenchmark();
            break;

        case 2:
            AccuracyBenchmark();
            break;

        case 3:
            NormalSimulation();
            break;

        default:
            std::cout << "Invalid mode selection.\n";
            break;
    }
}