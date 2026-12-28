#include "frame_performance.hpp"
#include "Modes.hpp"
#include "gravity_sim_3Dgrid_function.hpp"
#include "trajectory_csv.hpp"
#include <exception>

namespace
{
constexpr const char *kObjectInputFilePath = "input\\default_objects.csv";
}

// Simulation and compute configuration.
const double kGravitationalConstant = 6.6743e-11;
const glm::vec3 kInitialCameraPosition(0.0f, 1000.0f, 5000.0f);
const double kSpeedOfLight = 299792458.0;
double initMass = 5.0 * pow(10, 20) / 5;
int numRandomObjects = 200;
float gridSize = 10000.0f;
int gridDivisions = 50;

// Must match layout(local_size_x = 16, local_size_y = 16) in grid.comp.
extern constexpr GLuint kGridLocalSizeX = 16;
extern constexpr GLuint kGridLocalSizeY = 16;

// Mutable simulation and camera state.
bool running = true;
bool pause = false;
glm::vec3 cameraPos = kInitialCameraPosition;
glm::vec3 cameraFront = glm::vec3(0.0f, 0.0f, -1.0f);
glm::vec3 cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
float lastX = 400.0f;
float lastY = 300.0f;
float yaw = -90.0f;
float pitch = 0.0f;
double deltaTime = 0.0;
double lastFrame = 0.0;

// OpenGL resources and simulation objects shared by the render loop and callbacks.
std::vector<Object> objs = {};
GLuint gridVAO = 0;
GLuint gridEBO = 0;
GpuMemoryManager gpuMemoryManager;
size_t gridNodeCount = 0;
size_t gridIndexCount = 0;
size_t objectStateCapacity = 0;

// numerical error
double dt = 1.0 / 96.0;

int RunSimulation(GLFWwindow *window, FramePerformance *performance, TrajectoryCsv *accuracy)
{
    const double epsilon = 10.0;

    ShaderPrograms shaderPrograms;
    ShaderUniformLocations uniformLocations;
    ComputeUniformLocations computeUniformLocations;

    InitializeGlfwCallbacks(window);

    const double startTime = performance ? glfwGetTime() : 0.0;
    objs = LoadObjectsFromInputFile(kObjectInputFilePath);
    size_t objectCount = objs.size();
    if (performance)
    {
        performance->RecordInitialization(glfwGetTime() - startTime, objectCount);
    }
    std::cout << "Initial object count: " << objectCount << std::endl;

    CreateShaderProgram(shaderPrograms);
    InitializeComputeUniformLocations(shaderPrograms, computeUniformLocations);
    InitializeGridRenderingUniforms(shaderPrograms.gridRendering, uniformLocations);
    InitializeObjectRenderingUniforms(shaderPrograms.objectRendering, uniformLocations);
    CreateUnitSphere();

    const double startGridTime = performance ? glfwGetTime() : 0.0;
    std::vector<glm::vec4> gridVertices = CreateBaseGridGPU();
    std::vector<unsigned int> gridIndices = CreateGridIndices(gridDivisions);
    ComputePipeline(gridVertices);
    objectGpuState(0, objectCount);
    InitializeGridRenderingResources(gridVertices, gridIndices);

    if (performance)
    {
        std::cout << "Grid initialization time: " << (glfwGetTime() - startGridTime) * 1000.0
                  << " ms" << std::endl;
    }

    const auto numSteps = static_cast<std::size_t>(benchmarkDuration / dt);
    std::size_t simulationStep = 0;
    std::size_t numofFrames = 0;
    lastFrame = glfwGetTime();

    constexpr bool collectGpuTimestamps = true;
    if (performance)
    {
        glfwSwapInterval(0);
        performance->Begin(collectGpuTimestamps);
        performance->BeginBenchmark(0, numSteps);
    }

    while (!glfwWindowShouldClose(window) && running)
    {
        if (numofFrames <= numSteps)
        {
            std::cout << "Frame: " << numofFrames << ", Delta Time: " << deltaTime << " s"
                      << std::endl;
        }

        const double currentFrame = glfwGetTime();
        deltaTime = currentFrame - lastFrame;
        lastFrame = currentFrame;

        BeginFrame();
        UpdateCamera(shaderPrograms, uniformLocations, cameraPos);
        RunObjectStateSync(window, objectCount);

        const bool measure = performance && performance->SelectFrame(!pause && objectCount > 0);
        FramePerformance *timer = measure && collectGpuTimestamps ? performance : nullptr;
        using Stage = FramePerformance::GpuStage;

        if (measure)
        {
            performance->BeginSimulationStep(true);
        }

        RunGpuStage(timer, Stage::NBody,
                    [&]
                    {
                        RunGpuStateTransition(
                            shaderPrograms.nbodyCompute, shaderPrograms.integrateCompute,
                            computeUniformLocations, objectCount, epsilon, pause, dt, accuracy,
                            simulationStep, timer);
                    });

        if (measure)
        {
            performance->EndSimulationStep();
        }

        if (!pause)
        {
            ++simulationStep;
            if (accuracy && simulationStep > numSteps)
            {
                accuracy->Close();
                accuracy = nullptr;
            }
        }

        RunGpuStage(timer, Stage::Grid, [&]
                    { RunGridCompute(shaderPrograms.gridCompute, computeUniformLocations, objectCount); });
        RunGpuStage(timer, Stage::DrawGrid, [&]
                    { DrawGrid(shaderPrograms.gridRendering, gridVAO, gridIndexCount, uniformLocations); });
        RunGpuStage(timer, Stage::DrawObjects,
                    [&] { DrawObjects(shaderPrograms.objectRendering, objs); });

        glfwSwapBuffers(window);
        glfwPollEvents();
        ++numofFrames;

        if (performance)
        {
            performance->EndFrame(currentFrame);
        }
    }

    if (accuracy)
    {
        accuracy->Close();
    }
    if (performance)
    {
        performance->Shutdown();
    }

    Cleanup(shaderPrograms);
    return 0;
}

int PerformanceBenchmark(GLFWwindow *window)
{
    FramePerformance performance;
    return RunSimulation(window, &performance, nullptr);
}

int AccuracyBenchmark(GLFWwindow *window)
{
    TrajectoryCsv trajectory("optimized_gpu_accuracy");
    return RunSimulation(window, nullptr, &trajectory);
}

int NormalSimulation(GLFWwindow *window) { return RunSimulation(window, nullptr, nullptr); }

int main()
try
{
    GLFWwindow *window = StartGLU();
    if (window == nullptr)
    {
        return 1;
    }
    return RunMode(window, &PerformanceBenchmark, &AccuracyBenchmark, &NormalSimulation);
}
catch (const std::exception &error)
{
    std::cerr << "Simulation failed: " << error.what() << '\n';
    glfwTerminate();
    return 1;
}
