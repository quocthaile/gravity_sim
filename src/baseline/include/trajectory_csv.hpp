#pragma once

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <glm/glm.hpp>

template <typename PositionAt, typename MassAt>
double CalculateRmsRadius(std::size_t count, PositionAt positionAt, MassAt massAt)
{
    if (count == 0)
    {
        throw std::invalid_argument("Cannot calculate RMS radius without objects");
    }

    glm::dvec3 weightedPosition(0.0);
    double totalMass = 0.0;
    for (std::size_t i = 0; i < count; ++i)
    {
        const double mass = massAt(i);
        const glm::dvec3 position(positionAt(i));
        if (!std::isfinite(mass) || mass < 0.0 || !std::isfinite(position.x) ||
            !std::isfinite(position.y) || !std::isfinite(position.z))
        {
            throw std::runtime_error("Invalid object mass or position for RMS radius");
        }
        totalMass += mass;
        weightedPosition += mass * position;
    }
    if (!std::isfinite(totalMass) || totalMass <= 0.0)
    {
        throw std::runtime_error("Total mass must be positive for RMS radius");
    }
    const glm::dvec3 center = weightedPosition / totalMass;
    double sumSquaredDistance = 0.0;
    for (std::size_t i = 0; i < count; ++i)
    {
        const glm::dvec3 difference = glm::dvec3(positionAt(i)) - center;
        sumSquaredDistance += glm::dot(difference, difference);
    }
    const double result = std::sqrt(sumSquaredDistance / static_cast<double>(count));
    if (!std::isfinite(result))
    {
        throw std::runtime_error("Non-finite RMS radius");
    }
    return result;
}

class TrajectoryCsv
{
  public:
    explicit TrajectoryCsv(const std::string &prefix)
    {
        std::filesystem::create_directories("numerical_error");
        for (std::size_t number = 1;; ++number)
        {
            path_ = "numerical_error/" + prefix + "_" + std::to_string(number) + ".csv";
            errno = 0;
            file_ = std::fopen(path_.c_str(), "wx");
            if (file_ != nullptr)
            {
                break;
            }
            if (errno != EEXIST)
            {
                throw std::runtime_error("Cannot create CSV: " + path_);
            }
        }
        if (std::fputs("time,step,object_id,px,py,pz,vx,vy,vz,ax,ay,az,fx,fy,fz,rms_radius\n",
                       file_) == EOF)
        {
            std::fclose(file_);
            file_ = nullptr;
            throw std::runtime_error("Cannot write CSV header: " + path_);
        }
        std::cout << "Recording trajectory to " << path_ << '\n';
    }

    TrajectoryCsv(const TrajectoryCsv &) = delete;
    TrajectoryCsv &operator=(const TrajectoryCsv &) = delete;

    ~TrajectoryCsv()
    {
        if (file_ != nullptr)
        {
            std::fclose(file_);
        }
    }

    void WriteObject(std::size_t step, double dt, std::size_t objectId,
                     const glm::dvec3 &position, const glm::dvec3 &velocity,
                     const glm::dvec3 &acceleration, double mass, double rmsRadius)
    {
        if (std::fprintf(file_,
                         "%.17g,%zu,%zu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
                         "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                         static_cast<double>(step) * dt, step, objectId,
                         static_cast<double>(position.x), static_cast<double>(position.y),
                         static_cast<double>(position.z), static_cast<double>(velocity.x),
                         static_cast<double>(velocity.y), static_cast<double>(velocity.z),
                         static_cast<double>(acceleration.x), static_cast<double>(acceleration.y),
                         static_cast<double>(acceleration.z), static_cast<double>(mass) * acceleration.x,
                         static_cast<double>(mass) * acceleration.y,
                         static_cast<double>(mass) * acceleration.z, rmsRadius) < 0)
        {
            throw std::runtime_error("Error writing CSV: " + path_);
        }
    }

    void FinishStep()
    {
        if (std::fflush(file_) != 0)
        {
            throw std::runtime_error("Error flushing CSV: " + path_);
        }
    }

    void Close()
    {
        const int result = std::fclose(file_);
        file_ = nullptr;
        if (result != 0)
        {
            throw std::runtime_error("Error closing CSV: " + path_);
        }
    }

  private:
    std::string path_;
    std::FILE *file_ = nullptr;
};
