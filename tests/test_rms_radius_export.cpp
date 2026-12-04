#include "trajectory_csv.hpp"

#include <cmath>
#include <fstream>
#include <string>
#include <vector>

int main()
{
    std::vector<glm::vec3> positions = {{0, 0, 0}, {4, 0, 0}};
    std::vector<float> masses = {1, 3};
    const auto calculate = [&]() {
        return CalculateRmsRadius(positions.size(), [&](std::size_t i) { return positions[i]; },
                                  [&](std::size_t i) { return masses[i]; });
    };
    const double rms = calculate();
    if (std::abs(rms - std::sqrt(5.0)) > 1e-12)
        return 1;
    for (auto &position : positions)
        position += glm::vec3(100, -10, 4);
    if (std::abs(calculate() - rms) > 1e-12)
        return 2;
    positions.resize(1);
    masses.resize(1);
    if (calculate() != 0.0)
        return 3;
    masses[0] = 0;
    try
    {
        calculate();
        return 4;
    }
    catch (const std::runtime_error &)
    {
    }

    TrajectoryCsv csv("rms_test");
    csv.WriteObject(0, 0.5, 0, glm::vec3(0), glm::vec3(0), glm::vec3(0), 1, rms);
    csv.WriteObject(0, 0.5, 1, glm::vec3(4, 0, 0), glm::vec3(0), glm::vec3(0), 3, rms);
    csv.FinishStep();
    csv.Close();
    std::ifstream input("numerical_error/rms_test_1.csv");
    std::string header, first, second;
    std::getline(input, header);
    std::getline(input, first);
    std::getline(input, second);
    if (header != "time,step,object_id,px,py,pz,vx,vy,vz,ax,ay,az,fx,fy,fz,rms_radius" ||
        first.substr(first.rfind(',') + 1) != "2.236067977" ||
        second.substr(second.rfind(',') + 1) != "2.236067977")
        return 5;
    return 0;
}
