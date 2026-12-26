#include "gravity_sim_3Dgrid_function.hpp"
#include "runtime_directory.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

namespace
{
std::string RunMassAggregationBenchmark(GLuint boundingBoxShaderProgram,
                                        GLuint octreeBuildShaderProgram,
                                        GLuint massAggregationShaderProgram)
{
    constexpr std::uint32_t baseSeed = 20261118u;
    constexpr std::size_t repetitions = 3;
    const std::array<std::size_t, 3> objectCounts = {32, 128, 202};
    const std::array<const char *, 3> distributions = {"uniform", "clustered", "disk"};

    const auto now = std::chrono::system_clock::now();
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() %
        1000;
    const std::time_t currentTime = std::chrono::system_clock::to_time_t(now);
    std::tm localTime{};
#ifdef _WIN32
    localtime_s(&localTime, &currentTime);
#else
    localtime_r(&currentTime, &localTime);
#endif
    std::ostringstream timestamp;
    timestamp << std::put_time(&localTime, "%Y%m%d_%H%M%S") << '_' << std::setw(3)
              << std::setfill('0') << milliseconds;

    const std::filesystem::path resultRoot("numerical_error");
    std::filesystem::create_directories(resultRoot);
    std::filesystem::path runDirectory = resultRoot / ("run_" + timestamp.str());
    for (std::size_t suffix = 1; std::filesystem::exists(runDirectory); ++suffix)
    {
        runDirectory = resultRoot / ("run_" + timestamp.str() + "_" + std::to_string(suffix));
    }
    const std::filesystem::path massDirectory = runDirectory / "mass_aggregation";
    std::filesystem::create_directories(massDirectory);

    std::ofstream metadataFile(runDirectory / "run_metadata.json");
    std::ofstream inputFile(massDirectory / "mass_aggregation_input.csv");
    std::ofstream nodeFile(massDirectory / "mass_aggregation.csv");
    std::ofstream summaryFile(massDirectory / "mass_aggregation_summary.csv");
    if (!metadataFile || !inputFile || !nodeFile || !summaryFile)
    {
        throw std::runtime_error("Unable to create mass aggregation benchmark output files");
    }

    metadataFile << "{\n"
                 << "  \"phase\": 1,\n"
                 << "  \"name\": \"mass_aggregation\",\n"
                 << "  \"base_seed\": " << baseSeed << ",\n"
                 << "  \"repetitions\": " << repetitions << ",\n"
                 << "  \"object_counts\": [32, 128, 202],\n"
                 << "  \"distributions\": [\"uniform\", \"clustered\", \"disk\"],\n"
                 << "  \"mass_range\": [1.0e20, 3.0e23],\n"
                 << "  \"uniform_position_range\": [-12000.0, 12000.0],\n"
                 << "  \"cluster_center_positions\": [[-5000.0, -2500.0, -3000.0], "
                    "[4500.0, 3500.0, -2000.0], [500.0, -4000.0, 5000.0]],\n"
                 << "  \"cluster_offset_standard_deviation\": 900.0,\n"
                 << "  \"disk_radius_range\": [1000.0, 12000.0],\n"
                 << "  \"disk_thickness_standard_deviation\": 80.0,\n"
                 << "  \"repetitions_use_identical_saved_input\": true,\n"
                 << "  \"comparison_tolerance_absolute\": 1.0e-6,\n"
                 << "  \"comparison_tolerance_relative\": 1.0e-5,\n"
                 << "  \"mass_unit\": \"simulation mass unit\",\n"
                 << "  \"position_unit\": \"simulation distance unit\",\n"
                 << "  \"cases\": [\n";
    bool firstCase = true;
    for (std::size_t distributionIndex = 0; distributionIndex < distributions.size();
         ++distributionIndex)
    {
        for (const std::size_t objectCount : objectCounts)
        {
            const std::uint32_t seed =
                baseSeed + static_cast<std::uint32_t>(distributionIndex * 1000 + objectCount);
            if (!firstCase)
            {
                metadataFile << ",\n";
            }
            metadataFile << "    {\"distribution\": \"" << distributions[distributionIndex]
                         << "\", \"object_count\": " << objectCount << ", \"seed\": " << seed
                         << "}";
            firstCase = false;
        }
    }
    metadataFile << "\n  ]\n}\n";
    inputFile << "distribution,object_count,seed,object_id,mass,position_x,position_y,position_z\n";
    nodeFile << "distribution,object_count,seed,repeat,node_id,parent_node_id,is_leaf,child_count,"
                "child_node_ids,object_count_in_node,mass_gpu,mass_reference,mass_absolute_error,"
                "com_gpu_x,com_gpu_y,com_gpu_z,com_reference_x,com_reference_y,com_reference_z,"
                "com_absolute_error\n";
    summaryFile << "distribution,object_count,seed,repeat,node_count,leaf_count,"
                   "root_mass_absolute_error,root_com_absolute_error,max_mass_absolute_error,"
                   "max_com_absolute_error,status\n";
    nodeFile << std::setprecision(17);
    summaryFile << std::setprecision(17);

    ComputeUniformLocations locations;
    locations.boundingBoxObjectCount =
        glGetUniformLocation(boundingBoxShaderProgram, "u_objectCount");
    locations.boundingBoxObjectCapacity =
        glGetUniformLocation(boundingBoxShaderProgram, "u_objectCapacity");
    locations.octreeBuildObjectCount =
        glGetUniformLocation(octreeBuildShaderProgram, "u_objectCount");
    locations.octreeBuildObjectCapacity =
        glGetUniformLocation(octreeBuildShaderProgram, "u_objectCapacity");
    if (locations.boundingBoxObjectCount < 0 || locations.boundingBoxObjectCapacity < 0 ||
        locations.octreeBuildObjectCount < 0 || locations.octreeBuildObjectCapacity < 0)
    {
        throw std::runtime_error("Required Octree benchmark uniforms are unavailable");
    }

    for (std::size_t distributionIndex = 0; distributionIndex < distributions.size();
         ++distributionIndex)
    {
        const char *distribution = distributions[distributionIndex];
        for (const std::size_t objectCount : objectCounts)
        {
            const std::uint32_t seed =
                baseSeed + static_cast<std::uint32_t>(distributionIndex * 1000 + objectCount);
            std::mt19937 random(seed);
            std::uniform_real_distribution<float> coordinate(-12000.0f, 12000.0f);
            std::uniform_real_distribution<float> mass(1.0e20f, 3.0e23f);
            std::uniform_real_distribution<float> diskRadius(1000.0f, 12000.0f);
            std::uniform_real_distribution<float> angle(0.0f, 2.0f * glm::pi<float>());
            std::normal_distribution<float> clusterOffset(0.0f, 900.0f);
            std::normal_distribution<float> diskThickness(0.0f, 80.0f);
            const std::array<glm::vec3, 3> clusterCenters = {
                glm::vec3(-5000.0f, -2500.0f, -3000.0f),
                glm::vec3(4500.0f, 3500.0f, -2000.0f),
                glm::vec3(500.0f, -4000.0f, 5000.0f)};
            std::vector<Object> caseObjects;
            caseObjects.reserve(objectCount);
            for (std::size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
            {
                glm::vec3 position;
                if (std::strcmp(distribution, "uniform") == 0)
                {
                    position = glm::vec3(coordinate(random), coordinate(random), coordinate(random));
                }
                else if (std::strcmp(distribution, "clustered") == 0)
                {
                    const glm::vec3 center = clusterCenters[objectIndex % clusterCenters.size()];
                    position = center + glm::vec3(clusterOffset(random), clusterOffset(random),
                                                  clusterOffset(random));
                }
                else
                {
                    const float radius = diskRadius(random);
                    const float theta = angle(random);
                    position = glm::vec3(radius * std::cos(theta), diskThickness(random),
                                         radius * std::sin(theta));
                }
                caseObjects.emplace_back(position, glm::vec3(0.0f), mass(random));
            }
            for (const Object &object : caseObjects)
            {
                inputFile << distribution << ',' << objectCount << ',' << seed << ',' << object.id
                          << ',' << std::setprecision(9) << object.mass << ',' << object.position.x
                          << ',' << object.position.y << ',' << object.position.z << '\n';
            }

            for (std::size_t repeat = 1; repeat <= repetitions; ++repeat)
            {
                objs = caseObjects;
                objectGpuState(0, objectCount);
                RunOctreeConstruction(boundingBoxShaderProgram, octreeBuildShaderProgram,
                                      locations, objectCount);
                RunMassAggregation(massAggregationShaderProgram, objectCount, false);
                glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
                gpuMemoryManager.WaitForGpuCompletion();

                const MassAggregationValidation validation =
                    ValidateMassAggregation(objectCount);
                double maxMassError = 0.0;
                double maxComError = 0.0;
                for (const MassAggregationNodeResult &node : validation.nodes)
                {
                    maxMassError = std::max(maxMassError, node.massAbsoluteError);
                    maxComError = std::max(maxComError, node.comAbsoluteError);
                }
                for (const MassAggregationNodeResult &node : validation.nodes)
                {
                    nodeFile << distribution << ',' << objectCount << ',' << seed << ',' << repeat
                             << ',' << node.nodeIndex << ',';
                    if (node.parentIndex == std::numeric_limits<std::size_t>::max())
                    {
                        nodeFile << -1;
                    }
                    else
                    {
                        nodeFile << node.parentIndex;
                    }
                    nodeFile << ',' << (node.leaf ? 1 : 0) << ',' << node.childCount << ',';
                    for (std::size_t childOffset = 0; childOffset < node.childIndices.size();
                         ++childOffset)
                    {
                        if (childOffset != 0)
                        {
                            nodeFile << ';';
                        }
                        nodeFile << node.childIndices[childOffset];
                    }
                    nodeFile << ',' << node.objectCount << ',' << node.massGpu << ','
                             << node.massReference << ',' << node.massAbsoluteError << ','
                             << node.comGpu.x << ',' << node.comGpu.y << ',' << node.comGpu.z
                             << ',' << node.comReference.x << ',' << node.comReference.y << ','
                             << node.comReference.z << ',' << node.comAbsoluteError << '\n';
                }
                summaryFile << distribution << ',' << objectCount << ',' << seed << ',' << repeat
                            << ',' << validation.nodes.size() << ',' << validation.leafCount << ','
                            << validation.rootMassError << ',' << validation.rootComError << ','
                            << maxMassError << ',' << maxComError << ",PASS\n";
                std::cout << "Mass aggregation PASS: distribution=" << distribution
                          << ", objects=" << objectCount << ", repeat=" << repeat
                          << ", nodes=" << validation.nodes.size()
                          << ", leaves=" << validation.leafCount
                          << ", max_mass_error=" << maxMassError
                          << ", max_com_error=" << maxComError << std::endl;
            }
        }
    }

    objs.clear();
    objectGpuState(0, 0);
    RunOctreeConstruction(boundingBoxShaderProgram, octreeBuildShaderProgram, locations, 0);
    RunMassAggregation(massAggregationShaderProgram, 0, false);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    gpuMemoryManager.WaitForGpuCompletion();
    const MassAggregationValidation emptyValidation = ValidateMassAggregation(0);
    if (!emptyValidation.nodes.empty() || emptyValidation.activeObjectCount != 0)
    {
        throw std::runtime_error("Empty Octree mass aggregation validation returned node data");
    }
    summaryFile << "empty,0,0,1,0,0,0,0,0,0,PASS\n";
    std::cout << "Mass aggregation PASS: empty Octree, root aggregate is zero" << std::endl;

    if (!metadataFile.good() || !inputFile.good() || !nodeFile.good() || !summaryFile.good())
    {
        throw std::runtime_error("Failed while writing mass aggregation benchmark results");
    }
    return runDirectory.string();
}
} // namespace

int main()
{
    if (!gravity::use_executable_directory())
        return 1;

    GLFWwindow *window = StartGLU(true);
    if (window == nullptr)
    {
        return 1;
    }

    ShaderPrograms programs;
    try
    {
        programs.boundingBoxCompute = CreateComputeProgram("shaders/bounding_box.comp");
        programs.octreeBuildCompute = CreateComputeProgram("shaders/build_octree.comp");
        programs.massAggregationCompute = CreateComputeProgram("shaders/mass_aggregation.comp");

        objs = CreateObjects({}, numRandomObjects);
        ComputePipeline({glm::vec4(0.0f)});
        const std::string resultDirectory =
            RunMassAggregationBenchmark(programs.boundingBoxCompute, programs.octreeBuildCompute,
                                        programs.massAggregationCompute);
        std::cout << "Mass aggregation benchmark results: " << resultDirectory << std::endl;
    }
    catch (const std::exception &error)
    {
        std::cerr << "Mass aggregation benchmark failed: " << error.what() << std::endl;
        Cleanup(programs);
        return 1;
    }
    Cleanup(programs);
    return 0;
}

