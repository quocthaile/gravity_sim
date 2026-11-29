#pragma once

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <glm/glm.hpp>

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
        if (std::fputs("time,step,object_id,px,py,pz,vx,vy,vz,ax,ay,az,fx,fy,fz\n",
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
                     const glm::vec3 &position, const glm::vec3 &velocity,
                     const glm::vec3 &acceleration, float mass)
    {
        if (std::fprintf(file_,
                         "%.10g,%zu,%zu,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,"
                         "%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n",
                         static_cast<double>(step) * dt, step, objectId,
                         static_cast<double>(position.x), static_cast<double>(position.y),
                         static_cast<double>(position.z), static_cast<double>(velocity.x),
                         static_cast<double>(velocity.y), static_cast<double>(velocity.z),
                         static_cast<double>(acceleration.x), static_cast<double>(acceleration.y),
                         static_cast<double>(acceleration.z), static_cast<double>(mass) * acceleration.x,
                         static_cast<double>(mass) * acceleration.y,
                         static_cast<double>(mass) * acceleration.z) < 0)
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
