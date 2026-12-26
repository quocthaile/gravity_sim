#pragma once

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

class FramePerformance
{
  public:
    enum class GpuStage
    {
        Grid,
        NBody,
        OctreeBuild,
        MassAggregation,
        BarnesHutTraversal,
        Collision,
        Integration,
        DrawGrid,
        DrawObjects,
        Count
    };

    // Call after GLEW is initialized and an OpenGL context is current.
    void Begin(bool enableGpuQueries = true)
    {
        if (started_)
        {
            throw std::logic_error("Performance benchmark has already begun");
        }

        if (enableGpuQueries)
            InitializeGpuQueries();

        reportStart_ = glfwGetTime();
        // frameIndex_ = 0;
        framesInWindow_ = 0;
        started_ = true;
    }

    void RecordInitialization(double objectCreationSeconds, std::size_t objectCount)
    {
        objectCount_ = objectCount;
        hasObjectCount_ = true;
        std::cout << "Object creation time: " << objectCreationSeconds * 1000.0 << " ms\n"
                  << "Initial object count: " << objectCount_ << '\n';
    }

    // Call once per independent run. Warm-up counts completed simulation steps.
    void BeginBenchmark(std::size_t warmupSteps = 0, std::size_t measuredSteps = 960)
    {
        EnsureStarted();
        if (benchmarkActive_ || stepActive_ || activeGpuQueries_ != 0)
        {
            throw std::logic_error("Cannot begin benchmark while a measurement is active");
        }
        if (measuredSteps == 0)
        {
            throw std::invalid_argument("Benchmark must measure at least one step");
        }
        for (GpuQueryPool &pool : gpuQueries_)
        {
            CollectGpuResults(pool);
            for (bool pending : pool.pending)
            {
                if (pending)
                {
                    throw std::logic_error("Cannot begin benchmark with pending GPU queries");
                }
            }
            pool.benchmarkSeconds = 0.0;
            pool.benchmarkCount = 0;
        }
        warmupSteps_ = warmupSteps;
        measuredSteps_ = measuredSteps;
        completedSteps_ = 0;
        measuredCount_ = 0;
        benchmarkFrames_ = 0;
        benchmarkFrameSeconds_ = 0.0;
        benchmarkEachFrameMs.clear();
        benchmarkEachFrameMs.reserve(measuredSteps);
        stepSeconds_ = 0.0;
        cpuGridSeconds_ = 0.0;
        cpuGridCount_ = 0;
        measureRendering_ = false;
        minStepSeconds_ = std::numeric_limits<double>::infinity();
        maxStepSeconds_ = 0.0;
        benchmarkActive_ = true;
    }

    bool BenchmarkActive() const { return benchmarkActive_; }
    bool MeasuringStep() const { return stepActive_ && measuringStep_; }

    // Decide before physics because the baseline draws the grid before the simulation step.
    bool SelectFrame(bool eligible)
    {
        const bool runStep = benchmarkActive_ && eligible;
        measureRendering_ = runStep && completedSteps_ >= warmupSteps_;
        return runStep;
    }

    // The baseline computes the grid before physics, then records it after EndSimulationStep().
    void RecordCpuGrid(double seconds)
    {
        if (stepUsesGpu_ || !HasMeasuredStepForFrame())
            return;

        cpuGridSeconds_ += seconds;
        ++cpuGridCount_;
    }

    template <typename Work> void MeasureGpu(GpuStage stage, Work &&work)
    {
        EnsureStarted();
        const bool draw = IsDrawStage(stage);
        const bool validScope = (draw || stage == GpuStage::Grid) ? !stepActive_ : stepActive_;
        if (!gpuQueriesInitialized_ || !validScope || (!draw && !stepUsesGpu_))
        {
            throw std::logic_error("Invalid GPU timing scope");
        }
        if (!ShouldMeasureGpu(stage))
        {
            std::forward<Work>(work)();
            return;
        }
        if (!BeginGpuTiming(stage))
        {
            // Only wait when every slot for this stage is still in use.
            CollectGpuResults(GetPool(stage), true);
            if (!BeginGpuTiming(stage))
                throw std::runtime_error("No GPU timing query is available for this stage");
        }
        try
        {
            std::forward<Work>(work)();
        }
        catch (...)
        {
            EndGpuTiming(stage);
            throw;
        }
        EndGpuTiming(stage);
    }

    // Set gpuWork for steps that submit GPU simulation work.
    void BeginSimulationStep(bool gpuWork)
    {
        EnsureStarted();
        if (!benchmarkActive_ || stepActive_ || activeGpuQueries_ != 0)
        {
            throw std::logic_error("Cannot begin simulation step in the current state");
        }
        stepActive_ = true;
        measuringStep_ = completedSteps_ >= warmupSteps_;
        stepUsesGpu_ = gpuWork;
        if (measuringStep_)
        {
            if (gpuWork)
            {
                glFinish();
            }
            stepStart_ = Clock::now();
        }
    }

    void EndSimulationStep()
    {
        EnsureStarted();
        if (!stepActive_ || activeGpuQueries_ != 0)
        {
            throw std::logic_error("Cannot end simulation step in the current state");
        }
        if (measuringStep_)
        {
            if (stepUsesGpu_)
            {
                glFinish();
            }
            const double seconds = std::chrono::duration<double>(Clock::now() - stepStart_).count();
            stepSeconds_ += seconds;
            if (seconds < minStepSeconds_)
                minStepSeconds_ = seconds;
            if (seconds > maxStepSeconds_)
                maxStepSeconds_ = seconds;
            ++measuredCount_;

            for (GpuQueryPool &pool : gpuQueries_)
            {
                CollectGpuResults(pool, stepUsesGpu_);
            }
        }
        ++completedSteps_;
        stepActive_ = false;
        measuringStep_ = false;
    }

    // Returns false when all asynchronous query slots for this stage are still pending.
    bool BeginGpuTiming(GpuStage stage)
    {
        EnsureStarted();
        GpuQueryPool &pool = GetPool(stage);
        if (pool.activeQuery != -1)
        {
            throw std::logic_error("GPU timing stage is already active");
        }
        if (MeasuringStep() && !stepUsesGpu_)
        {
            throw std::logic_error("GPU timing requires a GPU simulation step");
        }
        for (std::size_t i = 0; i < kGpuQueryCount; ++i)
        {
            if (!pool.pending[i])
            {
                // Timestamp pairs can overlap; GL_TIME_ELAPSED queries cannot.
                glQueryCounter(pool.ids[2 * i], GL_TIMESTAMP);
                pool.activeQuery = static_cast<int>(i);
                pool.benchmarkPending[i] = ShouldMeasureGpu(stage);
                ++activeGpuQueries_;
                return true;
            }
        }
        return false;
    }

    void EndGpuTiming(GpuStage stage)
    {
        EnsureStarted();
        GpuQueryPool &pool = GetPool(stage);
        if (pool.activeQuery == -1)
        {
            throw std::logic_error("EndGpuTiming does not match the active GPU timing stage");
        }

        const std::size_t index = static_cast<std::size_t>(pool.activeQuery);
        glQueryCounter(pool.ids[2 * index + 1], GL_TIMESTAMP);
        pool.pending[index] = true;
        pool.activeQuery = -1;
        --activeGpuQueries_;
    }

    void EndFrame(double eachFrameStart)
    {
        EnsureStarted();
        if (activeGpuQueries_ != 0 || stepActive_)
        {
            throw std::logic_error("EndFrame called while a measurement is active");
        }

        const double eachFrameEnd = glfwGetTime();
        measureRendering_ = false;
        // Only a measured step advances the frame count. Skip warm-up and paused frames.
        if (benchmarkActive_ && measuredCount_ > benchmarkFrames_)
        {
            if (measuredCount_ != benchmarkFrames_ + 1)
                throw std::logic_error("Expected one measured step per frame");

            const double eachFrameSeconds = eachFrameEnd - eachFrameStart;
            benchmarkFrameSeconds_ += eachFrameSeconds;
            benchmarkEachFrameMs.push_back(eachFrameSeconds * 1000.0);
            ++benchmarkFrames_;
            if (benchmarkFrames_ == measuredSteps_)
            {
                if (benchmarkFrameSeconds_ <= 0.0)
                    throw std::logic_error("Invalid benchmark duration");

                // Both CPU and GPU simulations can still have pending draw timestamps.
                if (gpuQueriesInitialized_)
                {
                    for (GpuQueryPool &pool : gpuQueries_)
                        CollectGpuResults(pool, true);
                }

                benchmarkActive_ = false;
                PrintBenchmark();
            }
        }

        ++framesInWindow_;

        for (GpuQueryPool &pool : gpuQueries_)
        {
            CollectGpuResults(pool);
        }

        const double elapsed = eachFrameEnd - reportStart_;
        if (elapsed < 1.0 || framesInWindow_ == 0)
        {
            return;
        }

        const double fps = static_cast<double>(framesInWindow_) / elapsed;
        std::cout << "\nFPS: " << fps << "\nFrame time: " << 1000.0 / fps << " ms\n";
        PrintGpuAverage("Grid", GetPool(GpuStage::Grid));
        PrintGpuAverage("N-body", GetPool(GpuStage::NBody));
        PrintGpuAverage("Octree build", GetPool(GpuStage::OctreeBuild));
        PrintGpuAverage("Mass aggregation", GetPool(GpuStage::MassAggregation));
        PrintGpuAverage("Barnes-Hut traversal", GetPool(GpuStage::BarnesHutTraversal));
        PrintGpuAverage("Collision", GetPool(GpuStage::Collision));
        PrintGpuAverage("Integration", GetPool(GpuStage::Integration));
        std::cout << std::flush;

        reportStart_ = eachFrameEnd;
        framesInWindow_ = 0;
        for (GpuQueryPool &pool : gpuQueries_)
        {
            ResetGpuWindow(pool);
        }
    }

    void Shutdown()
    {
        if (activeGpuQueries_ != 0 || stepActive_)
        {
            throw std::logic_error("Shutdown called while a measurement is active");
        }
        if (benchmarkActive_)
        {
            std::cerr << "Benchmark stopped early: " << measuredCount_ << " of " << measuredSteps_
                      << " measured steps completed\n";
        }

        if (gpuQueriesInitialized_)
        {
            const GLsizei queryCount = static_cast<GLsizei>(2 * kGpuQueryCount);
            for (GpuQueryPool &pool : gpuQueries_)
            {
                glDeleteQueries(queryCount, pool.ids.data());
                pool = {};
            }
            gpuQueriesInitialized_ = false;
        }
        started_ = false;
        benchmarkActive_ = false;
    }

  private:
    static constexpr std::size_t kGpuQueryCount = 8;

    struct GpuQueryPool
    {
        std::array<GLuint, 2 * kGpuQueryCount> ids{};
        std::array<bool, kGpuQueryCount> pending{};
        std::array<bool, kGpuQueryCount> benchmarkPending{};
        int activeQuery = -1;
        double completedSeconds = 0.0;
        std::size_t completedCount = 0;
        double benchmarkSeconds = 0.0;
        std::size_t benchmarkCount = 0;
    };

    GpuQueryPool &GetPool(GpuStage stage)
    {
        return gpuQueries_.at(static_cast<std::size_t>(stage));
    }

    void InitializeGpuQueries()
    {
        if (gpuQueriesInitialized_)
        {
            return;
        }

        if ((!GLEW_VERSION_3_3 && !GLEW_ARB_timer_query) || glQueryCounter == nullptr)
        {
            throw std::runtime_error("GPU timestamp queries require OpenGL 3.3 or ARB_timer_query");
        }
        GLint timestampBits = 0;
        glGetQueryiv(GL_TIMESTAMP, GL_QUERY_COUNTER_BITS, &timestampBits);
        if (timestampBits == 0)
        {
            throw std::runtime_error("GPU timestamp queries are not supported");
        }

        const GLsizei queryCount = static_cast<GLsizei>(2 * kGpuQueryCount);

        for (GpuQueryPool &pool : gpuQueries_)
        {
            glGenQueries(queryCount, pool.ids.data());
            for (GLuint id : pool.ids)
            {
                if (id == 0)
                {
                    for (GpuQueryPool &allocatedPool : gpuQueries_)
                    {
                        glDeleteQueries(queryCount, allocatedPool.ids.data());
                        allocatedPool = {};
                    }

                    throw std::runtime_error("Fail to create GPU timing queries");
                }
            }
        }
        gpuQueriesInitialized_ = true;
    }

    void EnsureStarted() const
    {
        if (!started_)
        {
            throw std::logic_error("FramePerformance::Begin must be called first");
        }
    }

    bool HasMeasuredStepForFrame() const
    {
        return benchmarkActive_ && !stepActive_ && measuredCount_ == benchmarkFrames_ + 1;
    }

    static bool IsDrawStage(GpuStage stage)
    {
        return stage == GpuStage::DrawGrid || stage == GpuStage::DrawObjects;
    }

    bool ShouldMeasureGpu(GpuStage stage) const
    {
        if (IsDrawStage(stage))
            return measureRendering_;
        if (stage == GpuStage::Grid)
            return stepUsesGpu_ && HasMeasuredStepForFrame();
        return MeasuringStep();
    }

    static void CollectGpuResults(GpuQueryPool &pool, bool wait = false)
    {
        for (std::size_t i = 0; i < kGpuQueryCount; ++i)
        {
            if (!pool.pending[i])
            {
                continue;
            }

            GLint available = GL_TRUE;
            if (!wait)
            {
                glGetQueryObjectiv(pool.ids[2 * i + 1], GL_QUERY_RESULT_AVAILABLE, &available);
            }
            if (available == GL_FALSE)
            {
                continue;
            }

            GLuint64 startNanoseconds = 0;
            GLuint64 endNanoseconds = 0;
            glGetQueryObjectui64v(pool.ids[2 * i], GL_QUERY_RESULT, &startNanoseconds);
            glGetQueryObjectui64v(pool.ids[2 * i + 1], GL_QUERY_RESULT, &endNanoseconds);
            if (endNanoseconds < startNanoseconds)
            {
                throw std::runtime_error("GPU timestamp counter wrapped during measurement");
            }
            const double seconds = static_cast<double>(endNanoseconds - startNanoseconds) / 1.0e9;
            pool.completedSeconds += seconds;
            ++pool.completedCount;
            if (pool.benchmarkPending[i])
            {
                pool.benchmarkSeconds += seconds;
                ++pool.benchmarkCount;
                pool.benchmarkPending[i] = false;
            }
            pool.pending[i] = false;
        }
    }

    void PrintBenchmark() const
    {
        const std::size_t sampleCount = benchmarkEachFrameMs.size();
        if (sampleCount == 0 || sampleCount != benchmarkFrames_)
            throw std::logic_error("Invalid frame sample count");

        auto sortedEachFrameMs = benchmarkEachFrameMs;
        std::sort(sortedEachFrameMs.begin(), sortedEachFrameMs.end());
        // Nearest rank: ceil(0.99 * sampleCount), using integer arithmetic.
        const std::size_t p99Rank = sampleCount - sampleCount / 100;
        const double p99EachFrameMs = sortedEachFrameMs[p99Rank - 1];
        const double meanStepMs =
            stepSeconds_ * 1000.0 / static_cast<double>(measuredCount_);

        std::cout << "Benchmark warm-up steps: " << warmupSteps_
                  << "\nBenchmark measured steps: " << measuredCount_
                  << "\nBenchmark measured frames: " << benchmarkFrames_
                  << "\nTotal frame time (s): " << benchmarkFrameSeconds_
                  << "\nAverage FPS: " << static_cast<double>(benchmarkFrames_) / benchmarkFrameSeconds_
                  << "\nAverage frame time (ms): "
                  << 1000.0 * benchmarkFrameSeconds_ / static_cast<double>(benchmarkFrames_)
                  << "\nP99 frame time (ms): " << p99EachFrameMs
                  << "\nSimulation step time (ms): mean=" << meanStepMs
                  << ", min=" << minStepSeconds_ * 1000.0 << ", max=" << maxStepSeconds_ * 1000.0
                  << '\n'
                  << "Simulation throughput (steps/s): ";
        if (stepSeconds_ > 0.0)
            std::cout << static_cast<double>(measuredCount_) / stepSeconds_;
        else
            std::cout << "N/A";

        std::cout << '\n';
        const auto print = [](const char *name, const GpuQueryPool &pool)
        {
            if (pool.benchmarkCount == 0)
                return;
            std::cout << "Benchmark GPU " << name << " (samples=" << pool.benchmarkCount
                      << "): " << pool.benchmarkSeconds * 1000.0 / pool.benchmarkCount << " ms\n";
        };
        if (stepUsesGpu_)
        {
            const auto &nBody = gpuQueries_[static_cast<std::size_t>(GpuStage::NBody)];
            if (nBody.benchmarkCount == measuredCount_)
                print("N-body", nBody);
            else
                std::cout << "Benchmark GPU N-body: N/A (samples="
                          << nBody.benchmarkCount << "/" << measuredCount_ << ")\n";
        }
        else
        {
            // The baseline's measured step covers the entire CPU N-body update.
            std::cout << "Benchmark CPU N-body (samples=" << measuredCount_
                      << "): " << meanStepMs << " ms\n";
        }

        const auto &grid = gpuQueries_[static_cast<std::size_t>(GpuStage::Grid)];
        const auto gridCount = stepUsesGpu_ ? grid.benchmarkCount : cpuGridCount_;
        const double gridSeconds = stepUsesGpu_ ? grid.benchmarkSeconds : cpuGridSeconds_;
        std::cout << "Benchmark " << (stepUsesGpu_ ? "GPU" : "CPU") << " Grid";
        if (gridCount > 0 && gridCount == benchmarkFrames_)
            std::cout << " (samples=" << gridCount << "): "
                      << 1000.0 * gridSeconds / static_cast<double>(gridCount) << " ms\n";
        else
            std::cout << ": N/A (samples=" << gridCount << "/" << benchmarkFrames_ << ")\n";

        print("Octree build", gpuQueries_[static_cast<std::size_t>(GpuStage::OctreeBuild)]);
        print("Mass aggregation", gpuQueries_[static_cast<std::size_t>(GpuStage::MassAggregation)]);
        print("Barnes-Hut traversal",
              gpuQueries_[static_cast<std::size_t>(GpuStage::BarnesHutTraversal)]);
        print("Collision", gpuQueries_[static_cast<std::size_t>(GpuStage::Collision)]);
        print("Integration", gpuQueries_[static_cast<std::size_t>(GpuStage::Integration)]);

        const auto &drawGrid = gpuQueries_[static_cast<std::size_t>(GpuStage::DrawGrid)];
        const auto &drawObjects = gpuQueries_[static_cast<std::size_t>(GpuStage::DrawObjects)];
        if (drawGrid.benchmarkCount == benchmarkFrames_ &&
            drawObjects.benchmarkCount == benchmarkFrames_)
        {
            const double renderingMs =
                1000.0 * (drawGrid.benchmarkSeconds + drawObjects.benchmarkSeconds) /
                static_cast<double>(benchmarkFrames_);
            std::cout << "Benchmark GPU Rendering (samples=" << benchmarkFrames_
                      << "): " << renderingMs << " ms\n";
        }
        else
        {
            std::cout << "Benchmark GPU Rendering: N/A (DrawGrid=" << drawGrid.benchmarkCount
                      << ", DrawObjects=" << drawObjects.benchmarkCount
                      << ", frames=" << benchmarkFrames_ << ")\n";
        }
        std::cout << std::flush;
    }

    static void PrintGpuAverage(const char *stageName, const GpuQueryPool &pool)
    {
        if (pool.completedCount == 0)
            return;
        std::cout << "GPU " << stageName << " time: ";
        std::cout << 1000.0 * pool.completedSeconds / static_cast<double>(pool.completedCount)
                  << " ms\n";
    }

    static void ResetGpuWindow(GpuQueryPool &pool)
    {
        pool.completedSeconds = 0.0;
        pool.completedCount = 0;
    }

    double reportStart_ = 0.0;
    std::size_t framesInWindow_ = 0;
    std::size_t benchmarkFrames_ = 0;
    double benchmarkFrameSeconds_ = 0.0;
    std::vector<double> benchmarkEachFrameMs;
    std::size_t objectCount_ = 0;
    bool hasObjectCount_ = false;
    bool started_ = false;
    bool gpuQueriesInitialized_ = false;
    using Clock = std::chrono::steady_clock;
    Clock::time_point stepStart_{};
    bool benchmarkActive_ = false;
    bool stepActive_ = false;
    bool measuringStep_ = false;
    bool measureRendering_ = false;
    bool stepUsesGpu_ = false;
    std::size_t warmupSteps_ = 0;
    std::size_t measuredSteps_ = 0;
    std::size_t completedSteps_ = 0;
    std::size_t measuredCount_ = 0;
    double stepSeconds_ = 0.0;
    double cpuGridSeconds_ = 0.0;
    std::size_t cpuGridCount_ = 0;
    double minStepSeconds_ = 0.0;
    double maxStepSeconds_ = 0.0;
    std::size_t activeGpuQueries_ = 0;
    static constexpr std::size_t kStageCount = static_cast<std::size_t>(GpuStage::Count);
    std::array<GpuQueryPool, kStageCount> gpuQueries_{};
};

template <typename Work>
void RunGpuStage(FramePerformance *timer, FramePerformance::GpuStage stage, Work work)
{
    if (timer)
        timer->MeasureGpu(stage, work);
    else
        work();
}