#pragma once

#include <GLFW/glfw3.h>

inline constexpr double benchmarkDuration = 60.0;

using ModeFunction = int (*)(GLFWwindow*);

// Hiển thị menu và điều hướng đến chế độ được chọn.
inline int RunMode( GLFWwindow* window,
    ModeFunction PerformanceBenchmark,
    ModeFunction AccuracyBenchmark,
    ModeFunction NormalSimulation
) {
    
    glfwSetWindowTitle(window, "Gravity Simulation | 1: Performance | 2: Accuracy | 3: Normal Simulation");
    glfwSetInputMode(window, GLFW_STICKY_KEYS, GLFW_TRUE);

    ModeFunction selected = nullptr;
    const char* title = nullptr;

    while (!glfwWindowShouldClose(window) && selected == nullptr) {
        
        glfwWaitEvents();
        if (glfwWindowShouldClose(window)) {
            break;
        }

        if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS)
        {
            selected = PerformanceBenchmark;
            title = "Gravity Sim | Performance";
        }

        if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS)
        {
            selected = AccuracyBenchmark;
            title = "Gravity Sim | Accuracy";
        }

        if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS)
        {
            selected = NormalSimulation;
            title = "Gravity Sim | Normal Simulation";
        }
    
    }

    glfwSetInputMode(window, GLFW_STICKY_KEYS, GLFW_FALSE);
    if (selected == nullptr)
    {
        glfwTerminate();
        return 0;
    }

    glfwSetWindowTitle(window, title);
    return selected(window);
}