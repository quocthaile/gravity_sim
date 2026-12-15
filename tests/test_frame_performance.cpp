#include "frame_performance.hpp"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{
void Require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}
}

int main()
{
    if (!glfwInit())
    {
        std::cerr << "GLFW initialization failed\n";
        return 1;
    }
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow *window = glfwCreateWindow(64, 64, "Frame performance test", nullptr, nullptr);
    if (!window)
    {
        std::cerr << "OpenGL context creation failed\n";
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK)
    {
        std::cerr << "GLEW initialization failed\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
    while (glGetError() != GL_NO_ERROR)
    {
    }

    std::ostringstream output;
    std::streambuf *original = std::cout.rdbuf(output.rdbuf());
    int status = 0;
    try
    {
        FramePerformance performance;
        performance.Begin();
        bool rejectedEmptyBenchmark = false;
        try
        {
            performance.BeginBenchmark(0, 0);
        }
        catch (const std::invalid_argument &)
        {
            rejectedEmptyBenchmark = true;
        }
        Require(rejectedEmptyBenchmark, "Empty benchmark was accepted");
        performance.BeginBenchmark();
        for (int step = 0; step < 1960; ++step)
        {
            Require(performance.BenchmarkActive(), "Benchmark ended too early");
            performance.BeginSimulationStep(false);
            Require(performance.MeasuringStep() == (step >= 1000), "Incorrect warm-up boundary");
            performance.EndSimulationStep();
        }
        Require(!performance.BenchmarkActive(), "Benchmark did not finish");
        Require(output.str().find("Benchmark measured steps: 960") != std::string::npos,
                "Incorrect default sample count");

        output.str("");
        output.clear();
        performance.BeginBenchmark(1, 2);
        using Stage = FramePerformance::GpuStage;
        for (int step = 0; step < 3; ++step)
        {
            performance.BeginSimulationStep(true);
            performance.MeasureGpu(Stage::NBody, [&]() {
                performance.MeasureGpu(Stage::Collision, []() { glClear(GL_COLOR_BUFFER_BIT); });
                performance.MeasureGpu(Stage::Integration, []() { glClear(GL_COLOR_BUFFER_BIT); });
            });
            performance.EndSimulationStep();
        }
        Require(!performance.BenchmarkActive(), "GPU benchmark did not finish");
        const std::string result = output.str();
        Require(result.find("Benchmark measured steps: 2") != std::string::npos,
                "Incorrect GPU sample count");
        Require(result.find("Benchmark GPU N-body (samples=2): ") != std::string::npos,
                "Missing total GPU results");
        Require(result.find("Benchmark GPU Collision (samples=2): ") != std::string::npos,
                "Missing collision GPU results");
        Require(result.find("Benchmark GPU Integration (samples=2): ") != std::string::npos,
                "Missing integration GPU results");
        Require(glGetError() == GL_NO_ERROR, "OpenGL query failed");
        performance.Shutdown();
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    std::cout.rdbuf(original);
    glfwDestroyWindow(window);
    glfwTerminate();
    return status;
}
