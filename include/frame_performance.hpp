#pragma once

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>

class FramePerformance
{
  public:
    enum class GpuStage
    {
        Grid,
        NBody
    };

    // Call after GLEW is initialized and an OpenGL context is current.
    void Begin()
    {
        if (started_)
        {
            throw std::logic_error("Performance benchmark has already begun");
        }

        InitializeGpuQueries();
        reportStart_ = glfwGetTime();
        frameIndex_ = 0;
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

    // Returns false when all asynchronous query slots for this stage are still pending.
    bool BeginGpuTiming(GpuStage stage)
    {
        EnsureStarted();
        if (activeGpuStage_ != -1)
        {
            throw std::logic_error("GPU timing stages cannot be nested");
        }

        GpuQueryPool &pool = GetPool(stage);
        for (std::size_t i = 0; i < kGpuQueryCount; ++i)
        {
            if (!pool.pending[i])
            {
                glBeginQuery(GL_TIME_ELAPSED, pool.ids[i]);
                pool.activeQuery = static_cast<int>(i);
                activeGpuStage_ = static_cast<int>(stage);
                return true;
            }
        }
        return false;
    }

    void EndGpuTiming(GpuStage stage)
    {
        EnsureStarted();
        if (activeGpuStage_ != static_cast<int>(stage))
        {
            throw std::logic_error("EndGpuTiming does not match the active GPU timing stage");
        }

        GpuQueryPool &pool = GetPool(stage);
        glEndQuery(GL_TIME_ELAPSED);
        pool.pending[static_cast<std::size_t>(pool.activeQuery)] = true;
        pool.activeQuery = -1;
        activeGpuStage_ = -1;
    }

    void EndFrame(double gridSeconds = 0.0, double nBodySeconds = 0.0,
                  double deltaSeconds = 0.0)
    {
        EnsureStarted();
        if (activeGpuStage_ != -1)
        {
            throw std::logic_error("EndFrame called while GPU timing is active");
        }

        std::cout << "Frame: " << frameIndex_ << ", Delta Time: " << deltaSeconds << " s\n"
                  << "Grid rendering time: " << gridSeconds * 1000.0 << " ms\n"
                  << "N-body computation time: " << nBodySeconds * 1000.0 << " ms\n";
        ++frameIndex_;
        ++framesInWindow_;

        CollectGpuResults(gridQueries_);
        CollectGpuResults(nBodyQueries_);

        const double now = glfwGetTime();
        const double elapsed = now - reportStart_;
        if (elapsed < 1.0 || framesInWindow_ == 0)
        {
            return;
        }

        const double fps = static_cast<double>(framesInWindow_) / elapsed;
        std::cout << "Initial object count: ";
        if (hasObjectCount_)
        {
            std::cout << objectCount_;
        }
        else
        {
            std::cout << "unavailable";
        }
        std::cout << "\nFPS: " << fps << "\nFrame Time: " << 1.0 / fps << " s\n";
        PrintGpuAverage("Grid", gridQueries_);
        PrintGpuAverage("N-body", nBodyQueries_);
        std::cout << std::flush;

        reportStart_ = now;
        framesInWindow_ = 0;
        ResetGpuWindow(gridQueries_);
        ResetGpuWindow(nBodyQueries_);
    }

    void Shutdown()
    {
        if (activeGpuStage_ != -1)
        {
            throw std::logic_error("Shutdown called while GPU timing is active");
        }

        if (gpuQueriesInitialized_)
        {
            glDeleteQueries(static_cast<GLsizei>(kGpuQueryCount), gridQueries_.ids.data());
            glDeleteQueries(static_cast<GLsizei>(kGpuQueryCount), nBodyQueries_.ids.data());
            gridQueries_ = {};
            nBodyQueries_ = {};
            gpuQueriesInitialized_ = false;
        }
        started_ = false;
    }

  private:
    static constexpr std::size_t kGpuQueryCount = 4;

    struct GpuQueryPool
    {
        std::array<GLuint, kGpuQueryCount> ids{};
        std::array<bool, kGpuQueryCount> pending{};
        int activeQuery = -1;
        double completedSeconds = 0.0;
        std::size_t completedCount = 0;
    };

    static int StageIndex(GpuStage stage)
    {
        switch (stage)
        {
        case GpuStage::Grid:
            return 0;
        case GpuStage::NBody:
            return 1;
        }
        throw std::invalid_argument("Unknown GPU timing stage");
    }

    GpuQueryPool &GetPool(GpuStage stage)
    {
        return StageIndex(stage) == 0 ? gridQueries_ : nBodyQueries_;
    }

    void InitializeGpuQueries()
    {
        if (gpuQueriesInitialized_)
        {
            return;
        }

        glGenQueries(static_cast<GLsizei>(kGpuQueryCount), gridQueries_.ids.data());
        glGenQueries(static_cast<GLsizei>(kGpuQueryCount), nBodyQueries_.ids.data());
        for (GLuint id : gridQueries_.ids)
        {
            if (id == 0)
            {
                glDeleteQueries(static_cast<GLsizei>(kGpuQueryCount), gridQueries_.ids.data());
                glDeleteQueries(static_cast<GLsizei>(kGpuQueryCount), nBodyQueries_.ids.data());
                gridQueries_ = {};
                nBodyQueries_ = {};
                throw std::runtime_error("Failed to create GPU timing queries");
            }
        }
        for (GLuint id : nBodyQueries_.ids)
        {
            if (id == 0)
            {
                glDeleteQueries(static_cast<GLsizei>(kGpuQueryCount), gridQueries_.ids.data());
                glDeleteQueries(static_cast<GLsizei>(kGpuQueryCount), nBodyQueries_.ids.data());
                gridQueries_ = {};
                nBodyQueries_ = {};
                throw std::runtime_error("Failed to create GPU timing queries");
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

    static void CollectGpuResults(GpuQueryPool &pool)
    {
        for (std::size_t i = 0; i < kGpuQueryCount; ++i)
        {
            if (!pool.pending[i])
            {
                continue;
            }

            GLint available = GL_FALSE;
            glGetQueryObjectiv(pool.ids[i], GL_QUERY_RESULT_AVAILABLE, &available);
            if (available == GL_FALSE)
            {
                continue;
            }

            GLuint64 elapsedNanoseconds = 0;
            glGetQueryObjectui64v(pool.ids[i], GL_QUERY_RESULT, &elapsedNanoseconds);
            pool.completedSeconds += static_cast<double>(elapsedNanoseconds) / 1.0e9;
            ++pool.completedCount;
            pool.pending[i] = false;
        }
    }

    static void PrintGpuAverage(const char *stageName, const GpuQueryPool &pool)
    {
        std::cout << "GPU " << stageName << " time: ";
        if (pool.completedCount == 0)
        {
            std::cout << "n/a\n";
            return;
        }
        std::cout << 1000.0 * pool.completedSeconds / static_cast<double>(pool.completedCount)
                  << " ms\n";
    }

    static void ResetGpuWindow(GpuQueryPool &pool)
    {
        pool.completedSeconds = 0.0;
        pool.completedCount = 0;
    }

    double reportStart_ = 0.0;
    std::size_t frameIndex_ = 0;
    std::size_t framesInWindow_ = 0;
    std::size_t objectCount_ = 0;
    bool hasObjectCount_ = false;
    bool started_ = false;
    bool gpuQueriesInitialized_ = false;
    int activeGpuStage_ = -1;
    GpuQueryPool gridQueries_;
    GpuQueryPool nBodyQueries_;
};
