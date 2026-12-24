#include "frame_performance.hpp"

#include <cmath>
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

double ReadMetric(const std::string &report, const std::string &label)
{
    const auto pos = report.find(label);
    if (pos == std::string::npos)
        throw std::runtime_error("Missing metric: " + label);
    return std::stod(report.substr(pos + label.size()));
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
        using Stage = FramePerformance::GpuStage;
        const auto draw = [] { glClear(GL_COLOR_BUFFER_BIT); };
        performance.BeginBenchmark();
        // Fill all slots before selecting a frame. The first measured draw must drain and retry.
        while (performance.BeginGpuTiming(Stage::DrawGrid))
            performance.EndGpuTiming(Stage::DrawGrid);
        int gridDraws = 0;
        for (int step = 0; step < 960; ++step)
        {
            const double eachFrameStart = glfwGetTime();
            Require(performance.SelectFrame(true), "Benchmark ended too early");
            RunGpuStage(&performance, Stage::DrawGrid, [&] {
                ++gridDraws;
                draw();
            });
            performance.BeginSimulationStep(false);
            Require(performance.MeasuringStep(), "Unexpected warm-up in the default benchmark");
            performance.EndSimulationStep();
            performance.RecordCpuGrid(step % 2 == 0 ? 0.001 : 0.003);
            RunGpuStage(&performance, Stage::DrawObjects, draw);
            Require(performance.BenchmarkActive(), "Benchmark ended before frame completion");
            // After sorting 960 samples, rank 951 falls just below the nine slowest frames.
            if (step < 9)
                glfwSetTime(eachFrameStart + 1.0);
            else if (step == 9)
                glfwSetTime(eachFrameStart + 0.5);
            performance.EndFrame(eachFrameStart);
        }
        Require(!performance.BenchmarkActive(), "Benchmark did not finish");
        const std::string cpuReport = output.str();
        Require(ReadMetric(cpuReport, "Benchmark measured steps: ") == 960, "Incorrect step count");
        Require(ReadMetric(cpuReport, "Benchmark measured frames: ") == 960, "Incorrect frame count");
        Require(ReadMetric(cpuReport, "Benchmark CPU N-body (samples=960): ") ==
                    ReadMetric(cpuReport, "Simulation step time (ms): mean="),
                "CPU N-body time must equal the mean simulation step time");
        Require(cpuReport.find("Benchmark GPU N-body") == std::string::npos,
                "CPU benchmark reported GPU N-body time");
        Require(ReadMetric(cpuReport, "Benchmark CPU Grid (samples=960): ") == 2.0,
                "CPU grid time must average all samples in milliseconds");
        Require(cpuReport.find("Benchmark GPU Grid") == std::string::npos,
                "CPU benchmark reported GPU grid time");
        Require(gridDraws == 960, "Retrying a full query pool must execute each draw once");
        Require(ReadMetric(cpuReport, "Benchmark GPU Rendering (samples=960): ") >= 0.0,
                "CPU simulation must measure GPU draws on both sides of the physics step");
        Require(!performance.SelectFrame(true), "Completed benchmark selected another frame");
        const double seconds = ReadMetric(cpuReport, "Total frame time (s): ");
        const double fps = ReadMetric(cpuReport, "Average FPS: ");
        Require(seconds > 0.0 && std::abs(seconds * fps - 960.0) < 0.01, "Incorrect average FPS");
        Require(std::abs(ReadMetric(cpuReport, "P99 frame time (ms): ") - 500.0) < 5.0,
                "P99 must select the 951st sorted frame out of 960");

        const double extraFrame = glfwGetTime();
        glfwSetTime(extraFrame + 2.0);
        performance.EndFrame(extraFrame);
        Require(output.str().find("Average FPS: ", cpuReport.size()) == std::string::npos,
                "Repeated benchmark report");
        Require(output.str().find("\nFPS: ", cpuReport.size()) != std::string::npos,
                "Periodic FPS reporting stopped after benchmark");

        output.str("");
        output.clear();
        performance.BeginBenchmark(1, 2);
        for (int step = 0; step < 3; ++step)
        {
            const double eachFrameStart = glfwGetTime();
            Require(performance.SelectFrame(true), "Warm-up must run the CPU step");
            performance.MeasureGpu(Stage::DrawGrid, draw);
            performance.BeginSimulationStep(false);
            performance.EndSimulationStep();
            performance.MeasureGpu(Stage::DrawObjects, draw);
            if (step != 2)
                performance.RecordCpuGrid(0.001);
            glfwSetTime(eachFrameStart + 0.01);
            performance.EndFrame(eachFrameStart);
        }
        Require(output.str().find("Benchmark CPU Grid: N/A (samples=1/2)") != std::string::npos,
                "CPU grid must exclude previous runs and warm-up, and flag missing samples");
        Require(ReadMetric(output.str(), "Benchmark GPU Rendering (samples=2): ") >= 0.0,
                "Both baseline draws must skip warm-up and previous runs");

        output.str("");
        output.clear();
        performance.BeginBenchmark(1, 2);
        constexpr double eachFrameSeconds[] = {10.0, 1.0, 3.0};
        int gridRuns = 0;
        for (int step = 0; step < 3; ++step)
        {
            const double eachFrameStart = glfwGetTime();
            Require(performance.SelectFrame(true), "Warm-up must run the GPU step");
            performance.BeginSimulationStep(true);
            Require(performance.MeasuringStep() == (step != 0), "Incorrect warm-up boundary");
            performance.MeasureGpu(Stage::NBody, [&]() {
                performance.MeasureGpu(Stage::Collision, []() { glClear(GL_COLOR_BUFFER_BIT); });
                performance.MeasureGpu(Stage::Integration, []() { glClear(GL_COLOR_BUFFER_BIT); });
            });
            performance.EndSimulationStep();
            RunGpuStage(&performance, Stage::Grid, [&]() {
                ++gridRuns;
                glClear(GL_COLOR_BUFFER_BIT);
            });
            performance.MeasureGpu(Stage::DrawGrid, draw);
            performance.MeasureGpu(Stage::DrawObjects, draw);
            // Advance the GLFW clock without sleeping. Only the 1 s and 3 s frames count.
            glfwSetTime(eachFrameStart + eachFrameSeconds[step]);
            performance.EndFrame(eachFrameStart);
            if (step == 1)
            {
                const double pausedFrame = glfwGetTime();
                Require(!performance.SelectFrame(false), "Paused frame selected for benchmark");
                performance.MeasureGpu(Stage::Grid, []() { glClear(GL_COLOR_BUFFER_BIT); });
                performance.MeasureGpu(Stage::DrawGrid, draw);
                performance.MeasureGpu(Stage::DrawObjects, draw);
                glfwSetTime(pausedFrame + 10.0);
                performance.EndFrame(pausedFrame);
                Require(performance.BenchmarkActive(), "Paused frame counted as a measured frame");
            }
        }
        Require(!performance.BenchmarkActive(), "GPU benchmark did not finish");
        const std::string result = output.str();
        Require(result.find("Benchmark measured steps: 2") != std::string::npos,
                "Incorrect GPU sample count");
        Require(ReadMetric(result, "Benchmark measured frames: ") == 2, "Incorrect GPU frame count");
        Require(std::abs(ReadMetric(result, "Total frame time (s): ") - 4.0) < 0.01,
                "Unexpected GPU frame duration");
        Require(std::abs(ReadMetric(result, "Average FPS: ") - 0.5) < 0.002,
                "Average FPS must use total frame duration");
        Require(std::abs(ReadMetric(result, "P99 frame time (ms): ") - 3000.0) < 5.0,
                "P99 must exclude prior runs, warm-up and paused frames");
        Require(result.find("Benchmark GPU N-body (samples=2): ") != std::string::npos,
                "Missing total GPU results");
        Require(result.find("Benchmark CPU N-body") == std::string::npos,
                "GPU benchmark reported CPU N-body time");
        Require(gridRuns == 3, "GPU grid work must run during warm-up and measured frames");
        Require(ReadMetric(result, "Benchmark GPU Grid (samples=2): ") >= 0.0,
                "GPU grid must include the last frame and skip warm-up and paused frames");
        Require(result.find("Benchmark CPU Grid") == std::string::npos,
                "GPU benchmark reported CPU grid time");
        Require(ReadMetric(result, "Benchmark GPU Rendering (samples=2): ") >= 0.0,
                "GPU rendering must include the final frame and exclude warm-up and pause");
        Require(result.find("Benchmark GPU Collision (samples=2): ") != std::string::npos,
                "Missing collision GPU results");
        Require(result.find("Benchmark GPU Integration (samples=2): ") != std::string::npos,
                "Missing integration GPU results");

        for (int samples = 0; samples < 2; ++samples)
        {
            output.str("");
            output.clear();
            performance.BeginBenchmark(0, 2);
            for (int step = 0; step < 2; ++step)
            {
                const double eachFrameStart = glfwGetTime();
                performance.SelectFrame(true);
                performance.BeginSimulationStep(true);
                if (step < samples)
                    performance.MeasureGpu(Stage::NBody, []() { glClear(GL_COLOR_BUFFER_BIT); });
                performance.EndSimulationStep();
                if (step < samples)
                    performance.MeasureGpu(Stage::Grid, []() { glClear(GL_COLOR_BUFFER_BIT); });
                // Omit one draw in the last frame, testing each stage separately.
                if (step == 0 || samples == 0)
                    performance.MeasureGpu(Stage::DrawGrid, draw);
                if (step == 0 || samples == 1)
                    performance.MeasureGpu(Stage::DrawObjects, draw);
                performance.EndFrame(eachFrameStart);
            }
            const std::string incomplete = output.str();
            const std::string expected =
                "Benchmark GPU N-body: N/A (samples=" + std::to_string(samples) + "/2)";
            Require(incomplete.find(expected) != std::string::npos,
                    "Missing or incorrect GPU N-body sample count");
            Require(incomplete.find("Benchmark GPU N-body (samples=") == std::string::npos,
                    "Incomplete GPU samples produced an N-body average");
            const std::string expectedGrid =
                "Benchmark GPU Grid: N/A (samples=" + std::to_string(samples) + "/2)";
            Require(incomplete.find(expectedGrid) != std::string::npos,
                    "Missing or incorrect GPU grid sample count");
            Require(incomplete.find("Benchmark GPU Grid (samples=") == std::string::npos,
                    "Incomplete GPU samples produced a grid average");
            const std::string expectedRendering =
                "Benchmark GPU Rendering: N/A (DrawGrid=" + std::to_string(2 - samples) +
                ", DrawObjects=" + std::to_string(1 + samples) + ", frames=2)";
            Require(incomplete.find(expectedRendering) != std::string::npos,
                    "Rendering must report missing grid or object draws");
            Require(incomplete.find("Benchmark GPU Rendering (samples=") == std::string::npos,
                    "Incomplete draw samples produced a rendering average");
        }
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
