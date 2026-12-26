#include "frame_performance.hpp"
#include "Modes.hpp"
#include "gravity_sim_3Dgrid_function.hpp"
#include "runtime_directory.hpp"
#include "trajectory_csv.hpp"
#include <chrono>
#include <exception>

namespace
{
constexpr const char *kObjectInputFilePath = "input/default_objects.csv";
}

int RunSimulation(GLFWwindow *window, FramePerformance *performance,
                  TrajectoryCsv *accuracy) // int main() try
{
    double epsilon = 10.0;

    // Initialize OpenGL resources.
    ShaderPrograms shaderPrograms;
    ShaderUniformLocations uniformLocations;
    ComputeUniformLocations computeUniformLocations;
    // GLFWwindow *window = StartGLU();
    // if (window == nullptr)
    // {
    //     return 1;
    // }

    // Set up GLFW callbacks for user input and interaction.
    InitializeGlfwCallbacks(window);

    // const auto startTime = std::chrono::high_resolution_clock::now();

    const double startTime = performance ? glfwGetTime() : 0.0;

    try
    {
        objs = LoadObjectsFromInputFile(kObjectInputFilePath);
    }
    catch (const std::exception &error)
    {
        std::cerr << "Failed to initialize objects from input file: " << error.what() << std::endl;
        return 1;
    }

    // objs = CreateObjects({}, 198);
    // std::cout << "Object list: " << std::endl;
    // for (size_t i = 0; i < objs.size(); ++i)
    // {
    //     const Object &obj = objs[i];
    //     std::cout << "Object " << i + 1 << ":";
    //     std::cout << "   Mass: " << obj.mass << std::endl;
    //     std::cout << "   Radius: " << obj.radius << std::endl;
    //     std::cout << "   Position: " << obj.position.x << ", " << obj.position.y << ", "
    //               << obj.position.z << std::endl;
    //     std::cout << "   Velocity: " << obj.velocity.x << ", " << obj.velocity.y << ", "
    //               << obj.velocity.z << std::endl;
    //     std::cout << "   Density: " << obj.density << std::endl;
    // }
    // const auto endObjectTime = std::chrono::high_resolution_clock::now();
    // const auto objectCreationDuration =
    //     std::chrono::duration_cast<std::chrono::milliseconds>(endObjectTime - startTime);
    // std::cout << "Object creation time: " << objectCreationDuration.count() << " ms" <<
    // std::endl;

    size_t objectCount = objs.size();
    if (performance)
        performance->RecordInitialization(glfwGetTime() - startTime, objectCount);

    
    std::cout << "Initial object count: " << objectCount << std::endl;

    // Create shader programs, then initialize rendering uniforms and camera position.
    CreateShaderProgram(shaderPrograms);
    InitializeComputeUniformLocations(shaderPrograms, computeUniformLocations);

    // Initialize rendering uniforms for grid and object rendering.
    InitializeGridRenderingUniforms(shaderPrograms.gridRendering, uniformLocations);
    InitializeObjectRenderingUniforms(shaderPrograms.objectRendering, uniformLocations);

    // Create a unit sphere mesh for object rendering.
    CreateUnitSphere();

    // Initialize the grid pipeline for GPU computation.
    // const auto startGridTime = std::chrono::high_resolution_clock::now();
    const double startGridTime = performance ? glfwGetTime() : 0.0;

    std::vector<glm::vec4> gridVertices = CreateBaseGridGPU();
    std::vector<unsigned int> gridIndices = CreateGridIndices(gridDivisions);

    // Create GPU buffers first: the grid VAO sources vertices directly from DeformedGrid.
    ComputePipeline(gridVertices);
    objectGpuState(0, objectCount);
    InitializeGridRenderingResources(gridVertices, gridIndices);

    // Initialize the grid compute pipeline with the base positions of the grid vertices.
    // const auto endGridTime = std::chrono::high_resolution_clock::now();
    // std::cout << "Grid initialization time: "
    //           << std::chrono::duration_cast<std::chrono::milliseconds>(endGridTime -
    //           startGridTime)
    //                  .count()
    //           << " ms" << std::endl;

    if (performance)
    {
        std::cout << "Grid initialization time: " << (glfwGetTime() - startGridTime) * 1000.0
                  << " ms" << std::endl;
    }

    // int frameCount = 0;
    // double fps = 0.0;
    // double frameTime = 0.0;
    // std::cout << "Starting main loop..." << std::endl;
    // auto startLoopTime = std::chrono::high_resolution_clock::now();

    // constexpr double measurementDuration = 10.0;
    // const auto numSteps = static_cast<std::size_t>(measurementDuration / dt);
    // std::size_t simulationStep = 0;
    // TrajectoryCsv trajectory("optimized_accuracy");
    // // Main loop: runs until the window is closed or the simulation is stopped.
     int numofFrames = 0;
    // constexpr float barnesHutTheta = 0.5f;

    const auto numSteps = accuracy ? static_cast<std::size_t>(10.0 / dt) : 0;

    std::size_t simulationStep = 0;

    constexpr double barnesHutTheta = 0.5;

    lastFrame = static_cast<double>(glfwGetTime());

    constexpr bool collectGpuTimestamps = true;
    if (performance)
    {
        glfwSwapInterval(0);
        performance->Begin(collectGpuTimestamps);
        performance->BeginBenchmark(0, 960);
    }

    while (!glfwWindowShouldClose(window) && running == true)
    {
         std::cout << "Frame: " << numofFrames << ", Delta Time: " << deltaTime << " s" <<
         std::endl;

        // Calculate delta time for smooth motion and physics updates.
        double currentFrame = glfwGetTime(); // đổi từ float qua double
        deltaTime = currentFrame - lastFrame;
        lastFrame = currentFrame;

        BeginFrame();
        UpdateCamera(shaderPrograms, uniformLocations, cameraPos);

        RunObjectStateSync(window, objectCount);

        const bool measure = performance && performance->SelectFrame(!pause && objectCount > 0);
        FramePerformance *timer = measure && collectGpuTimestamps ? performance : nullptr;
        using Stage = FramePerformance::GpuStage;

        if (measure)
            performance->BeginSimulationStep(true);

        RunGpuStage(timer, Stage::NBody,
                    [&]
                    {
                        RunGpuStage(timer, Stage::OctreeBuild,
                                    [&]
                                    {
                                        RunOctreeConstruction(shaderPrograms.boundingBoxCompute,
                                                              shaderPrograms.octreeBuildCompute,
                                                              computeUniformLocations, objectCount);
                                    });
                        RunGpuStage(timer, Stage::MassAggregation,
                                    [&]
                                    {
                                        RunMassAggregation(shaderPrograms.massAggregationCompute,
                                                           objectCount, false);
                                    });
                        RunBarnesHutStateTransition(
                            shaderPrograms.barnesHutCompute, shaderPrograms.collisionCompute,
                            shaderPrograms.integrateCompute, computeUniformLocations, objectCount,
                            epsilon, barnesHutTheta, pause, dt, accuracy, simulationStep, timer);
                    });

        if (measure)
            performance->EndSimulationStep();

        // RunOctreeConstruction(shaderPrograms.boundingBoxCompute,
        // shaderPrograms.octreeBuildCompute,
        //                       computeUniformLocations, objectCount);
        // RunMassAggregation(shaderPrograms.massAggregationCompute, objectCount, false);
        // RunBarnesHutStateTransition(
        //     shaderPrograms.barnesHutCompute, shaderPrograms.collisionCompute,
        //     shaderPrograms.integrateCompute, computeUniformLocations, objectCount, epsilon,
        //     barnesHutTheta, pause, dt, accuracy, simulationStep);

        // if (!pause)
        // {
        //     ++simulationStep;
        // }

        if (!pause)
        {
            ++simulationStep;

            if (accuracy && simulationStep > numSteps)
            {
                accuracy->Close();
                accuracy = nullptr;
            }
        }
        RunGpuStage(timer, Stage::Grid,
                    [&]
                    {
                        RunGridCompute(shaderPrograms.gridCompute, computeUniformLocations,
                                       objectCount);
                    });
        RunGpuStage(timer, Stage::DrawGrid, [&] {
            DrawGrid(shaderPrograms.gridRendering, gridVAO, gridIndexCount, uniformLocations);
        });
        RunGpuStage(timer, Stage::DrawObjects,
                    [&] { DrawObjects(shaderPrograms.objectRendering, objs); });
        // Swap buffers and poll for events.
        glfwSwapBuffers(window);
        glfwPollEvents();
        // Update frame count and calculate FPS every second.
        // frameCount++;
        // auto CurrentFrameTime = std::chrono::high_resolution_clock::now();
        // auto frameDuration =
        //     std::chrono::duration_cast<std::chrono::milliseconds>(CurrentFrameTime -
        //     startLoopTime);
        // if (frameDuration.count() >= 1000.0)
        // {
        //     fps = frameCount / (frameDuration.count() / 1000.0);
        //     frameTime = 1.0 / fps;
        //     std::cout << "Object count: " << objectCount << std::endl;
        //     std::cout << "CurrentState buffer: "
        //               << gpuMemoryManager.Get(BufferRole::CurrentState).Handle()
        //               << ", NextState buffer: "
        //               << gpuMemoryManager.Get(BufferRole::NextState).Handle() << std::endl;
        //     std::cout << "FPS: " << fps << std::endl
        //               << "Frame Time: " << frameTime << " s" << std::endl;
        //     startLoopTime = CurrentFrameTime;
        //     frameCount = 0;
        // }
         numofFrames++;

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
        performance->Shutdown();

    // Main loop ends when window is closed or running is set to false.
    // Cleanup OpenGL resources and exit.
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
    TrajectoryCsv trajectory("optimized_accuracy");
    return RunSimulation(window, nullptr, &trajectory);
}

int NormalSimulation(GLFWwindow *window) { return RunSimulation(window, nullptr, nullptr); }

int main()
try
{
    if (!gravity::use_executable_directory())
        return 1;

    GLFWwindow *window = StartGLU();
    if (window == nullptr)
        return 1;

    return RunMode(window, &PerformanceBenchmark, &AccuracyBenchmark, &NormalSimulation);
}
catch (const std::exception &error)
{
    std::cerr << "Simulation failed: " << error.what() << '\n';
    glfwTerminate();
    return 1;
}