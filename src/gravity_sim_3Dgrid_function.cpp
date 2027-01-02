#include "gravity_sim_3Dgrid_function.hpp"
#include "trajectory_csv.hpp"
#include "frame_performance.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

struct ObjectMesh
{
    GLuint objectVAO = 0;
    GLuint objectVBO = 0;
    GLsizei vertexCount = 0;
};

ObjectMesh objectMesh;

namespace
{
constexpr GLuint kBoundsMaxGroups = 64u;
constexpr bool kEnableTreeReuse = true;
constexpr double kRootMargin = 0.001;
constexpr bool kPrintTreeStats = false;
constexpr GLuint kBhTeamMin = 33u;
void InitializeBhVariants();
constexpr std::size_t kBoundsWords = 16u + 24u * kBoundsMaxGroups;
constexpr GLintptr kMassBase = kBoundsWords * sizeof(std::uint32_t);
constexpr std::size_t kMassJobs = kOctreeMaxDepth + 2u;
constexpr std::size_t kPoolHeaderWord = kBoundsWords + 4u * kMassJobs;
constexpr std::size_t kPoolSlotsWord = kPoolHeaderWord + sizeof(GpuPoolHeader) / 4u;
static_assert(kPoolHeaderWord * 4u == 6496u && kPoolSlotsWord * 4u == 6544u);

std::size_t ScratchWords(std::size_t nodeCapacity)
{
    constexpr std::size_t stride = sizeof(GpuPoolSlot) / sizeof(std::uint32_t);
    if (nodeCapacity > (std::numeric_limits<std::size_t>::max() - kPoolSlotsWord) / stride)
        throw std::length_error("Octree pool capacity overflow");
    return kPoolSlotsWord + nodeCapacity * stride;
}
static_assert(kMassBase == 6208 && sizeof(GLuint) == 4u);
constexpr GLuint kBuildFinish = kOctreeMaxDepth + 2u;
constexpr GLuint kBuildFused = kOctreeMaxDepth + 3u;
constexpr GLuint kMigrate = kOctreeMaxDepth + 4u;
constexpr GLintptr kLevelBase = 64;
constexpr GLintptr kLevelStride = 16;
static_assert(kOctreeMaxDepth == 16u && kOctreeLeafCapacity == 1u);
constexpr GLintptr kWideBase = kLevelBase + (kOctreeMaxDepth + 1u) * kLevelStride;
static_assert(kBoundsWords * sizeof(std::uint32_t) >=
              kWideBase + (kOctreeMaxDepth + 1u) * sizeof(std::uint32_t));

std::size_t RootIndexCapacity(std::size_t capacity)
{
    if (capacity > std::numeric_limits<std::uint32_t>::max() / 2u ||
        capacity > std::numeric_limits<std::size_t>::max() / 2u)
        throw std::length_error("Root index ping-pong capacity overflow");
    return 2u * capacity;
}
void ValidateOctreeStorageCapacity(std::size_t objectCapacity, std::size_t nodeCapacity)
{
    GLint64 maxStorageBlockSize = 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxStorageBlockSize);
    if (maxStorageBlockSize <= 0)
    {
        throw std::runtime_error("OpenGL reported an invalid maximum SSBO block size");
    }

    const auto validateBuffer =
        [maxStorageBlockSize](const char *name, std::size_t elementSize, std::size_t capacity)
    {
        if (elementSize == 0 || capacity > std::numeric_limits<std::size_t>::max() / elementSize)
        {
            throw std::length_error(std::string(name) + " capacity overflows addressable memory");
        }
        const std::size_t byteSize = capacity * elementSize;
        if (byteSize > static_cast<std::uint64_t>(maxStorageBlockSize) ||
            byteSize > static_cast<std::size_t>(std::numeric_limits<GLsizeiptr>::max()))
        {
            throw std::length_error(std::string(name) +
                                    " exceeds the OpenGL shader storage block limit");
        }
    };

    validateBuffer("MassField", sizeof(GpuMassAggregate), nodeCapacity);
    validateBuffer("OctreeNodes", sizeof(GpuOctreeNode), nodeCapacity);
    validateBuffer("ObjectIndexList", sizeof(GpuObjectIndex), RootIndexCapacity(objectCapacity));
    validateBuffer("ObjectLeafIndex", sizeof(GpuObjectIndex), objectCapacity);
    validateBuffer("OctreeMetadata", sizeof(GpuOctreeMetadata), 1);
    validateBuffer("TemporaryStorage", sizeof(std::uint32_t), ScratchWords(nodeCapacity));
}

void ResetOctreeMetadata()
{
    std::array<std::uint32_t, kPoolSlotsWord> prefix{};
    prefix[kPoolHeaderWord + 1u] = kInvalidOctreeIndex; // root
    prefix[kPoolHeaderWord + 3u] = kInvalidOctreeIndex; // freeHead
    gpuMemoryManager.Upload(BufferRole::TemporaryStorage, prefix.data(), sizeof(prefix),
                            prefix.size());
    const GpuOctreeMetadata metadata =
        MakeUninitializedOctreeMetadata(gpuMemoryManager.Get(BufferRole::OctreeNodes).Capacity());
    gpuMemoryManager.Upload(BufferRole::OctreeMetadata, &metadata, sizeof(metadata), 1);
}

void ValidateOctreeBindings()
{
    constexpr BufferRole octreeRoles[] = {
        BufferRole::MassField,      BufferRole::OctreeNodes,     BufferRole::ObjectIndexList,
        BufferRole::OctreeMetadata, BufferRole::ObjectLeafIndex, BufferRole::TemporaryStorage,
    };

    for (const BufferRole role : octreeRoles)
    {
        GLint boundBuffer = 0;
        glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, BindingFor(role), &boundBuffer);
        if (boundBuffer != static_cast<GLint>(gpuMemoryManager.Get(role).Handle()))
        {
            throw std::runtime_error("Octree SSBO is not bound to its assigned binding point");
        }
    }
}
} // namespace

// Tolerances for float comparison: absolute for values near zero, relative for large magnitudes
// (e.g. mass ~1e22) where a fixed absolute epsilon would be meaningless.
constexpr double kDoubleAbsEpsilon = 1e-6;
constexpr double kDoubleRelEpsilon = 1e-5;

bool IsNearlyEqual(double left, double right)
{
    if (left == right) // Fast path; also handles matching infinities.
    {
        return true;
    }
    const double diff = std::fabs(left - right);
    const double scale = std::max(std::fabs(left), std::fabs(right));
    return diff <= std::max(kDoubleAbsEpsilon, kDoubleRelEpsilon * scale);
}

bool IsSameVec4(const glm::vec4 &left, const glm::vec4 &right)
{
    return IsNearlyEqual(left.x, right.x) && IsNearlyEqual(left.y, right.y) &&
           IsNearlyEqual(left.z, right.z) && IsNearlyEqual(left.w, right.w);
}

bool IsSameVec4(const glm::dvec4 &left, const glm::dvec4 &right)
{
    return left.x == right.x && left.y == right.y && left.z == right.z && left.w == right.w;
}

std::uint32_t AllocateObjectId()
{
    // Monotonic, deterministic within one run: IDs follow Object construction order and are never
    // reused, so they stay unique among simultaneously existing objects.
    static std::uint32_t nextObjectId = kInvalidObjectId + 1;
    if (nextObjectId == std::numeric_limits<std::uint32_t>::max())
    {
        throw std::overflow_error("Object ID space exhausted");
    }
    return nextObjectId++;
}

std::string LoadShaderSource(const std::string &filePath)
{
    std::ifstream shaderFile(filePath);
    if (!shaderFile)
    {
        throw std::runtime_error("Unable to open shader file: " + filePath);
    }
    return std::string(std::istreambuf_iterator<char>(shaderFile),
                       std::istreambuf_iterator<char>());
}

void CreateShaderProgram(ShaderPrograms &shaderPrograms)
{
    shaderPrograms.gridRendering = CreateGraphicsProgram("shaders/grid.vert", "shaders/grid.frag");
    shaderPrograms.objectRendering =
        CreateGraphicsProgram("shaders/objects.vert", "shaders/objects.frag");
    shaderPrograms.gridCompute = CreateComputeProgram("shaders/grid.comp");
    shaderPrograms.boundingBoxCompute = CreateComputeProgram("shaders/bounding_box.comp");
    shaderPrograms.octreeBuildCompute = CreateComputeProgram("shaders/build_octree.comp");
    shaderPrograms.massAggregationCompute = CreateComputeProgram("shaders/mass_aggregation.comp");
    shaderPrograms.barnesHutCompute = CreateComputeProgram("shaders/barnes_hut.comp");
    shaderPrograms.collisionCompute = CreateComputeProgram("shaders/collision.comp");
    // shaderPrograms.nbodyCompute = CreateComputeProgram("shaders/nbody.comp");
    shaderPrograms.integrateCompute = CreateComputeProgram("shaders/integrate.comp");
    InitializeBhVariants();
}

void InitializeComputeUniformLocations(const ShaderPrograms &programs,
                                       ComputeUniformLocations &locations)
{
    const auto getRequiredLocation = [](GLuint program, const char *programName,
                                        const char *uniformName) -> GLint
    {
        const GLint location = glGetUniformLocation(program, uniformName);
        if (location == -1)
        {
            throw std::runtime_error("Required uniform '" + std::string(uniformName) +
                                     "' not found in compute program '" + programName + "'");
        }
        return location;
    };

    locations.boundingBoxObjectCount =
        getRequiredLocation(programs.boundingBoxCompute, "boundingBoxCompute", "u_objectCount");
    locations.boundingBoxObjectCapacity =
        getRequiredLocation(programs.boundingBoxCompute, "boundingBoxCompute", "u_objectCapacity");
    locations.octreeBuildObjectCount =
        getRequiredLocation(programs.octreeBuildCompute, "octreeBuildCompute", "u_objectCount");
    locations.octreeBuildObjectCapacity =
        getRequiredLocation(programs.octreeBuildCompute, "octreeBuildCompute", "u_objectCapacity");

    locations.barnesHutObjectCount =
        getRequiredLocation(programs.barnesHutCompute, "barnesHutCompute", "u_objectCount");
    locations.barnesHutGravitationalConstant = getRequiredLocation(
        programs.barnesHutCompute, "barnesHutCompute", "u_gravitationalConstant");
    locations.barnesHutEpsilon =
        getRequiredLocation(programs.barnesHutCompute, "barnesHutCompute", "u_epsilon");
    locations.barnesHutTheta =
        getRequiredLocation(programs.barnesHutCompute, "barnesHutCompute", "u_theta");
    locations.barnesHutDt =
        getRequiredLocation(programs.barnesHutCompute, "barnesHutCompute", "u_dt");
    locations.collisionObjectCount =
        getRequiredLocation(programs.collisionCompute, "collisionCompute", "u_objectCount");

    // locations.nbodyObjectCount =
    //     getRequiredLocation(programs.nbodyCompute, "nbodyCompute", "u_objectCount");
    // locations.nbodyGravitationalConstant = getRequiredLocation(
    //     programs.nbodyCompute, "nbodyCompute", "u_gravitationalConstant");
    // locations.nbodyEpsilon = getRequiredLocation(programs.nbodyCompute, "nbodyCompute",
    // "u_epsilon");

    locations.integrateObjectCount =
        getRequiredLocation(programs.integrateCompute, "integrateCompute", "u_objectCount");
    locations.integratePaused =
        getRequiredLocation(programs.integrateCompute, "integrateCompute", "u_paused");
    locations.integrateDt =
        getRequiredLocation(programs.integrateCompute, "integrateCompute", "u_dt");

    locations.integrateG =
        getRequiredLocation(programs.integrateCompute, "integrateCompute", "u_G");

    locations.integrateEpsilon =
        getRequiredLocation(programs.integrateCompute, "integrateCompute", "u_epsilon");

    locations.gridObjectCount =
        getRequiredLocation(programs.gridCompute, "gridCompute", "u_objectCount");
    locations.gridWidth = getRequiredLocation(programs.gridCompute, "gridCompute", "u_gridWidth");
    locations.gridHeight = getRequiredLocation(programs.gridCompute, "gridCompute", "u_gridHeight");
}

glm::mat4 CreateScenePerspectiveProjection()
{
    return glm::perspective(glm::radians(45.0f), 800.0f / 600.0f, 0.1f, 750000.0f);
}

void InitializeGridRenderingUniforms(GLuint gridProgram, ShaderUniformLocations &uniformLocations)
{
    glUseProgram(gridProgram);
    uniformLocations.gridModel = glGetUniformLocation(gridProgram, "model");
    uniformLocations.gridObjectColor = glGetUniformLocation(gridProgram, "objectColor");
    uniformLocations.gridView = glGetUniformLocation(gridProgram, "view");
    uniformLocations.gridProjection = glGetUniformLocation(gridProgram, "projection");

    const glm::mat4 projection = CreateScenePerspectiveProjection();
    glUniformMatrix4fv(uniformLocations.gridProjection, 1, GL_FALSE, glm::value_ptr(projection));
}

void InitializeObjectRenderingUniforms(GLuint objectProgram,
                                       ShaderUniformLocations &uniformLocations)
{
    glUseProgram(objectProgram);
    uniformLocations.objectView = glGetUniformLocation(objectProgram, "view");
    uniformLocations.objectProjection = glGetUniformLocation(objectProgram, "projection");

    const glm::mat4 projection = CreateScenePerspectiveProjection();
    glUniformMatrix4fv(uniformLocations.objectProjection, 1, GL_FALSE, glm::value_ptr(projection));
}

void InitializeGlfwCallbacks(GLFWwindow *window)
{
    // Mouse callbacks for camera rotation and zooming.
    glfwSetCursorPosCallback(window, MouseCallback);
    glfwSetScrollCallback(window, ScrollCallback);
    glfwSetKeyCallback(window, KeyCallback);
    // Mouse button callback for creating and launching objects.
    glfwSetMouseButtonCallback(window, MouseButtonCallback);
    // GLFW_CURSOR_NORMAL allows the mouse to move freely and be visible, enabling camera rotation
    // with the right mouse button.
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
}

void PrintComputeLimits()
{
    GLint maxSsboBindings = 0;
    GLint64 maxSsboBlockSize = 0;
    GLint maxComputeStorageBlocks = 0;
    GLint maxWorkGroupInvocations = 0;
    GLint maxSharedMemorySize = 0;
    GLint maxWorkGroupSize[3] = {};
    GLint maxWorkGroupCount[3] = {};

    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxSsboBindings);
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxSsboBlockSize);
    glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &maxComputeStorageBlocks);
    glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &maxWorkGroupInvocations);
    glGetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &maxSharedMemorySize);

    for (GLuint dimension = 0; dimension < 3; ++dimension)
    {
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, dimension, &maxWorkGroupSize[dimension]);
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, dimension, &maxWorkGroupCount[dimension]);
    }

    std::cout << "OpenGL compute limits" << std::endl;
    std::cout << "  SSBO binding points: " << maxSsboBindings << " (valid indices: 0 - "
              << maxSsboBindings - 1 << ")" << std::endl;
    std::cout << "  Max SSBO block size: " << maxSsboBlockSize << " bytes" << std::endl;
    std::cout << "  Compute shader SSBO blocks: " << maxComputeStorageBlocks << std::endl;
    std::cout << "  Max work-group size: " << maxWorkGroupSize[0] << " x " << maxWorkGroupSize[1]
              << " x " << maxWorkGroupSize[2] << std::endl;
    std::cout << "  Max invocations per work-group: " << maxWorkGroupInvocations << std::endl;
    std::cout << "  Max work-group count: " << maxWorkGroupCount[0] << " x " << maxWorkGroupCount[1]
              << " x " << maxWorkGroupCount[2] << std::endl;
    std::cout << "  Max shared memory per work-group: " << maxSharedMemorySize << " bytes"
              << std::endl;
}

GLFWwindow *StartGLU(bool hidden)
{
    // Initialize GLFW and create a window with an OpenGL context.
    if (!glfwInit())
    {
        std::cout << "Failed to initialize GLFW." << std::endl;
        return nullptr;
    }
    // Request OpenGL 4.4 core for immutable buffer storage and persistent mapping.
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 4);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    if (hidden)
    {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }
    // Create a window with the specified dimensions and title.
    GLFWwindow *window = glfwCreateWindow(800, 600, "GRAVITY SIMULATION - 3D GRID", NULL, NULL);
    if (!window)
    {
        std::cerr << "Failed to create GLFW window." << std::endl;
        glfwTerminate();
        return nullptr;
    }
    glfwMakeContextCurrent(window);
    // Initialize GLEW to load OpenGL function pointers.
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK)
    {
        std::cerr << "Failed to initialize GLEW." << std::endl;
        glfwTerminate();
        return nullptr;
    }
    if (!GLEW_VERSION_4_4)
    {
        std::cerr << "OpenGL 4.4 is required for persistent mapped buffer storage." << std::endl;
        glfwDestroyWindow(window);
        glfwTerminate();
        return nullptr;
    }
    std::cout << "OpenGL version: " << glGetString(GL_VERSION) << std::endl;
    // Print compute limits for debugging purposes.
    PrintComputeLimits();
    // Enable depth testing and set the viewport dimensions.
    glEnable(GL_DEPTH_TEST);
    glViewport(0, 0, 800, 600);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    return window;
}

GLuint CreateGraphicsProgram(const std::string &vertexFilePath, const std::string &fragmentFilePath)
{
    const std::string vertexSource = LoadShaderSource(vertexFilePath);
    const std::string fragmentSource = LoadShaderSource(fragmentFilePath);
    const char *vertexSourceData = vertexSource.c_str();
    const char *fragmentSourceData = fragmentSource.c_str();
    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertexShader, 1, &vertexSourceData, nullptr);
    glCompileShader(vertexShader);

    GLint success;
    glGetShaderiv(vertexShader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        char infoLog[512];
        glGetShaderInfoLog(vertexShader, 512, nullptr, infoLog);
        std::cerr << "Vertex shader compilation failed: " << infoLog << std::endl;
    }

    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragmentShader, 1, &fragmentSourceData, nullptr);
    glCompileShader(fragmentShader);

    glGetShaderiv(fragmentShader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        char infoLog[512];
        glGetShaderInfoLog(fragmentShader, 512, nullptr, infoLog);
        std::cerr << "Fragment shader compilation failed: " << infoLog << std::endl;
    }

    GLuint renderingShaderProgram = glCreateProgram();
    glAttachShader(renderingShaderProgram, vertexShader);
    glAttachShader(renderingShaderProgram, fragmentShader);
    glLinkProgram(renderingShaderProgram);

    glGetProgramiv(renderingShaderProgram, GL_LINK_STATUS, &success);
    if (!success)
    {
        char infoLog[512];
        glGetProgramInfoLog(renderingShaderProgram, 512, nullptr, infoLog);
        std::cerr << "Shader program linking failed: " << infoLog << std::endl;
    }

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    return renderingShaderProgram;
}

namespace
{
GLuint CompileComputeSource(const std::string &computeSource)
{
    // const std::string computeSource = LoadShaderSource(filePath);
    GLuint computeShader = glCreateShader(GL_COMPUTE_SHADER);
    const char *source = computeSource.c_str();
    glShaderSource(computeShader, 1, &source, nullptr);
    glCompileShader(computeShader);

    GLint success = GL_FALSE;
    glGetShaderiv(computeShader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        GLint infoLogLength = 0;
        glGetShaderiv(computeShader, GL_INFO_LOG_LENGTH, &infoLogLength);
        std::string infoLog(static_cast<size_t>(infoLogLength), '\0');
        glGetShaderInfoLog(computeShader, infoLogLength, nullptr, infoLog.data());
        glDeleteShader(computeShader);
        throw std::runtime_error("Compute shader compilation failed: " + infoLog);
    }

    GLuint computeShaderProgram = glCreateProgram();
    glAttachShader(computeShaderProgram, computeShader);
    glLinkProgram(computeShaderProgram);

    glGetProgramiv(computeShaderProgram, GL_LINK_STATUS, &success);
    if (!success)
    {
        GLint infoLogLength = 0;
        glGetProgramiv(computeShaderProgram, GL_INFO_LOG_LENGTH, &infoLogLength);
        std::string infoLog(static_cast<size_t>(infoLogLength), '\0');
        glGetProgramInfoLog(computeShaderProgram, infoLogLength, nullptr, infoLog.data());
        glDeleteShader(computeShader);
        glDeleteProgram(computeShaderProgram);
        throw std::runtime_error("Compute program linking failed: " + infoLog);
    }

    glDeleteShader(computeShader);
    return computeShaderProgram;
}

struct BhDim3
{
    GLuint x, y, z;
    constexpr GLuint Count() const { return x * y * z; }
};

struct BhVariant
{
    BhDim3 local;
    GLuint team = 0;
};

struct BhLaunch
{
    GLuint program;
    BhDim3 local;
    BhDim3 grid;
    bool team;
};

constexpr BhDim3 kBhDfsLocal{4u, 2u, 4u};
static_assert(kBhTeamMin == kBhDfsLocal.Count() + 1u);
BhVariant bhVariants[] = {{kBhDfsLocal}, {{4u, 4u, 4u}}, {{8u, 2u, 8u}}, {{8u, 4u, 8u}}};
GLuint bhGridLimit = 0;

BhDim3 SelectBhGrid(GLuint n)
{
    if (n > (std::numeric_limits<GLuint>::max() - 1u) / kOctreeMaxDepth)
        throw std::length_error("Barnes-Hut object count exceeds octree capacity");

    GLuint side = 1u;
    while (side < bhGridLimit && side * side * side < n)
        ++side;
    BhDim3 best{side, side, side};
    if (best.Count() <= n)
        return best;

    for (GLuint y = 2u; y < side; ++y)
    {
        const GLuint upper = std::min(4u * y, bhGridLimit);
        for (GLuint z = y; z <= upper; ++z)
        {
            if (std::uint64_t{y} * z * z > best.Count())
                break;
            const GLuint x = std::max(z, 1u + (n - 1u) / (y * z));
            if (x > upper || x > 2u * z)
                continue;
            const auto groups = std::uint64_t{x} * y * z;
            const GLuint gap = x - z;
            const GLuint bestGap = best.x - best.z;
            if (groups < best.Count() ||
                (groups == best.Count() && (gap < bestGap || (gap == bestGap && y < best.y))))
                best = {x, y, z};
        }
    }
    return best;
}

void DestroyBhVariants()
{
    for (auto &v : bhVariants)
    {
        if (v.team != 0u)
            glDeleteProgram(v.team);
        v.team = 0u;
    }
    bhGridLimit = 0u;
}

void InitializeBhVariants()
{
    GLint maxThreads = 0, sharedBytes = 0;
    GLint sizes[3] = {}, groups[3] = {};
    glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &maxThreads);
    glGetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &sharedBytes);
    for (GLuint axis = 0u; axis < 3u; ++axis)
    {
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, axis, &sizes[axis]);
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, axis, &groups[axis]);
    }
    const GLint limit = std::min({groups[0], groups[1], groups[2]});
    auto supported = [&](BhDim3 d)
    {
        return static_cast<GLint>(d.x) <= sizes[0] && static_cast<GLint>(d.y) <= sizes[1] &&
               static_cast<GLint>(d.z) <= sizes[2] && static_cast<GLint>(d.Count()) <= maxThreads;
    };
    if (limit < 1 || !supported(kBhDfsLocal))
        throw std::runtime_error("Insufficient 3D compute resources for Barnes-Hut");
    const auto source = LoadShaderSource("shaders/barnes_hut.comp");
    const auto end = source.find('\n');

    if (source.compare(0, 8, "#version") != 0 || end == std::string::npos)
        throw std::runtime_error("Missing #version in barnes_hut.comp");
    DestroyBhVariants();
    bhGridLimit = static_cast<GLuint>(limit);
    try
    {
        for (auto &v : bhVariants)
        {
            const BhDim3 d = v.local;
            const GLint budget = static_cast<GLint>(64u * d.Count() + 256u);
            if (!supported(d) || sharedBytes < budget)
                continue;
            std::string code = source;
            code.insert(end + 1, "#define BH_X " + std::to_string(d.x) + "\n#define BH_Y " +
                                     std::to_string(d.y) + "\n#define BH_Z " + std::to_string(d.z) +
                                     "\n#define BH_TEAM 1\n");
            v.team = CompileComputeSource(code);
        }
    }
    catch (...)
    {
        DestroyBhVariants();
        throw;
    }
}

BhLaunch SelectBhLaunch(GLuint defaultProgram, GLuint n)
{
    if (n == 0u || bhGridLimit == 0u || defaultProgram == 0u)
        throw std::logic_error("Invalid Barnes-Hut dispatch");

    if (n < kBhTeamMin)
        return {defaultProgram, kBhDfsLocal, {1u, 1u, 1u}, false};

    const BhVariant *chosen = nullptr;
    for (const auto &v : bhVariants)
    {
        if (v.team == 0u)
            continue;
        chosen = &v;
        if (n <= v.local.Count())
            break;
    }
    if (chosen == nullptr)
        throw std::runtime_error("No supported Barnes-Hut Team variant");
    return {chosen->team, chosen->local, SelectBhGrid(n), true};
}

struct BoundsVariant
{
    GLuint program = 0;
    GLuint localX = 0;
    GLuint buildProgram = 0;
    GLuint massProgram = 0;
};

BoundsVariant boundsVariants[] = {{0, 64}, {0, 128}, {0, 256}};
GLuint boundsGroupLimit = 0;
void DestroyBoundsVariants()
{
    for (auto &v : boundsVariants)
    {
        if (v.program != 0)
            glDeleteProgram(v.program);
        v.program = 0;
        if (v.buildProgram != 0)
            glDeleteProgram(v.buildProgram);
        v.buildProgram = 0;
        if (v.massProgram != 0)
            glDeleteProgram(v.massProgram);
        v.massProgram = 0;
    }
    boundsGroupLimit = 0;
}

void InitializeBoundsVariants()
{
    GLint maxThreads = 0, maxX = 0, maxGroups = 0, sharedBytes = 0;
    glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &maxThreads);
    glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, 0, &maxX);
    glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, &maxGroups);
    glGetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &sharedBytes);

    const GLint boundsLimit = (sharedBytes - 256) / 73;
    const GLint treeLimit = (sharedBytes - 512) / 5;
    const GLint massLimit = sharedBytes / 64;
    const GLint limit = std::min({maxThreads, maxX, boundsLimit, treeLimit, massLimit});
    if (limit < 32 || maxGroups < 1)
        throw std::runtime_error("Insufficient compute resources for octree shaders");

    const auto source = LoadShaderSource("shaders/bounding_box.comp");
    const auto end = source.find('\n');
    if (source.compare(0, 8, "#version") != 0 || end == std::string::npos)
        throw std::runtime_error("Missing #version in bounding_box.comp");

    const auto buildSource = LoadShaderSource("shaders/build_octree.comp");
    const auto buildEnd = buildSource.find('\n');
    if (buildSource.compare(0, 8, "#version") != 0 || buildEnd == std::string::npos)
        throw std::runtime_error("Missing #version in build_octree.comp");

    const auto massSource = LoadShaderSource("shaders/mass_aggregation.comp");
    const auto massEnd = massSource.find('\n');
    if (massSource.compare(0, 8, "#version") != 0 || massEnd == std::string::npos)
        throw std::runtime_error("Missing #version in mass_aggregation.comp");
    DestroyBoundsVariants();
    boundsGroupLimit = std::min(kBoundsMaxGroups, static_cast<GLuint>(maxGroups));
    try
    {
        for (auto &v : boundsVariants)
        {
            if (v.localX > static_cast<GLuint>(limit))
                break;
            std::string variant = source;
            variant.insert(end + 1, "#define LOCAL_X " + std::to_string(v.localX) + "\n");
            v.program = CompileComputeSource(variant);
            std::string buildVariant = buildSource;
            buildVariant.insert(buildEnd + 1, "#define LOCAL_X " + std::to_string(v.localX) + "\n");
            v.buildProgram = CompileComputeSource(buildVariant);
            std::string massVariant = massSource;
            massVariant.insert(massEnd + 1, "#define LOCAL_X " + std::to_string(v.localX) + "\n");
            v.massProgram = CompileComputeSource(massVariant);
        }
    }
    catch (...)
    {
        DestroyBoundsVariants();
        throw;
    }
}

void DispatchBounds(GLuint defaultProgram, GLuint defaultBuild, const ComputeUniformLocations &locations,
                    GLuint objectCount, GLuint capacity)
{
    if (boundsGroupLimit == 0 || defaultProgram == 0 || defaultBuild == 0)
        throw std::logic_error("Bounding box programs are not initialized");

    BoundsVariant selected{defaultProgram, 32};
    for (const auto &v : boundsVariants)
    {
        if (objectCount <= selected.localX || v.program == 0)
            break;
        selected = v;
    }
    const GLuint needed = objectCount == 0 ? 1u : 1u + (objectCount - 1u) / selected.localX;
    const GLuint groups = std::min(needed, boundsGroupLimit);
    glUseProgram(selected.program);
    glUniform1ui(locations.boundingBoxObjectCount, objectCount);
    glUniform1ui(locations.boundingBoxObjectCapacity, capacity);
    glUniform1ui(3, groups);
    glUniform1ui(4, kEnableTreeReuse ? 1u : 0u);
    glUniform1d(5, kRootMargin);
    const auto runPass = [](GLuint pass, GLuint count)
    {
        glUniform1ui(2, pass);
        glDispatchCompute(count, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    };
        runPass(0u, groups);
    glUseProgram(selected.buildProgram != 0u ? selected.buildProgram : defaultBuild);
    glUniform1ui(locations.octreeBuildObjectCount, objectCount);
    glUniform1ui(locations.octreeBuildObjectCapacity, capacity);
    runPass(kMigrate, 1u);
    glUseProgram(selected.program);
    if (groups == 1u)
    {
        runPass(4u, 1u);
        return;
    }
    runPass(1u, groups); // Reset and reduce only for a rebuild.
    runPass(2u, 1u);     // Exclusive offsets for at most 64 groups.
    runPass(3u, groups); // Compact into B and publish per-group histograms.
    runPass(5u, groups); // Read B and scatter into A in octant order.
}

BoundsVariant SelectOctreeVariant(GLuint objectCount)
{
    BoundsVariant selected{0u, 32u};
    for (const auto &v : boundsVariants)
    {
        if (objectCount <= selected.localX || v.buildProgram == 0u || v.massProgram == 0u)
            break;
        selected = v;
    }
    return selected;
}

void DispatchTree(GLuint defaultProgram, const ComputeUniformLocations &locations,
                  GLuint objectCount, GLuint capacity, GLuint scratch)
{
    if (boundsGroupLimit == 0u || defaultProgram == 0u || scratch == 0u)
        throw std::logic_error("Tree build resources are not initialized");

    const auto selected = SelectOctreeVariant(objectCount);
    const GLuint localX = selected.localX;
    const GLuint program = selected.buildProgram != 0u ? selected.buildProgram : defaultProgram;

    glUseProgram(program);
    glUniform1ui(locations.octreeBuildObjectCount, objectCount);
    glUniform1ui(locations.octreeBuildObjectCapacity, capacity);
    glUniform1ui(3, boundsGroupLimit);
    const GLuint wideThreshold = std::max(8u, localX / 8u);
    glUniform1ui(4, wideThreshold);
    if constexpr (kPrintTreeStats)
        std::cout << "Tree localX=" << localX << " wideThreshold=" << wideThreshold << '\n';

    if (objectCount <= localX)
    {
        glUniform1ui(2, kBuildFused);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        return;
    }
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, scratch);
    glUniform1ui(2, 0u);
    glDispatchCompute(1, 1, 1);
    constexpr GLbitfield publish = GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT;
    glMemoryBarrier(publish);
    for (GLuint depth = 0u; depth <= kOctreeMaxDepth; ++depth)
    {
        glUniform1ui(2, depth + 1u);
        glDispatchComputeIndirect(kLevelBase + kLevelStride * depth);
        glMemoryBarrier(publish);
    }
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    glUniform1ui(2, kBuildFinish);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void DispatchMass(GLuint defaultProgram, GLuint objectCount, GLuint scratch)
{
    if (boundsGroupLimit == 0u || defaultProgram == 0u || scratch == 0u)
        throw std::logic_error("Mass aggregation resources are not initialized");
    const auto selected = SelectOctreeVariant(objectCount);
    glUseProgram(selected.massProgram != 0u ? selected.massProgram : defaultProgram);
    if (objectCount > selected.localX)
    {
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, scratch);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        for (GLuint depth = kOctreeMaxDepth; depth > 0u; --depth)
        {
            glUniform1ui(0, depth);
            glDispatchComputeIndirect(kMassBase + kLevelStride * depth);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    }
    glUniform1ui(0, 0u);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

} // namespace

GLuint CreateComputeProgram(const std::string &filePath)
{
    return CompileComputeSource(LoadShaderSource(filePath));
}

void CreateMeshBuffers(GLuint &VAO, GLuint &VBO, const float *vertices, size_t vertexCount,
                       GLuint *EBO, const unsigned int *indices, size_t indexCount)
{
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);

    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertexCount * sizeof(float), vertices, GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void *)0);
    glEnableVertexAttribArray(0);

    if (EBO != nullptr)
    {
        glGenBuffers(1, EBO);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, *EBO);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indexCount * sizeof(unsigned int), indices,
                     GL_STATIC_DRAW);
    }

    glBindVertexArray(0);
}

void CreateUnitSphere()
{
    if (objectMesh.objectVAO != 0)
    {
        return;
    }

    std::vector<float> meshVertices;
    constexpr int stacks = 10;
    constexpr int sectors = 10;
    for (int stack = 0; stack < stacks; ++stack)
    {
        const float theta1 = (static_cast<float>(stack) / stacks) * glm::pi<float>();
        const float theta2 = (static_cast<float>(stack + 1) / stacks) * glm::pi<float>();
        for (int sector = 0; sector < sectors; ++sector)
        {
            const float phi1 = (static_cast<float>(sector) / sectors) * 2.0f * glm::pi<float>();
            const float phi2 = (static_cast<float>(sector + 1) / sectors) * 2.0f * glm::pi<float>();
            const glm::vec3 v1 = SphericalToCartesian(1.0f, theta1, phi1);
            const glm::vec3 v2 = SphericalToCartesian(1.0f, theta1, phi2);
            const glm::vec3 v3 = SphericalToCartesian(1.0f, theta2, phi1);
            const glm::vec3 v4 = SphericalToCartesian(1.0f, theta2, phi2);
            meshVertices.insert(meshVertices.end(),
                                {v1.x, v1.y, v1.z, v2.x, v2.y, v2.z, v3.x, v3.y, v3.z, v2.x, v2.y,
                                 v2.z, v4.x, v4.y, v4.z, v3.x, v3.y, v3.z});
        }
    }

    objectMesh.vertexCount = static_cast<GLsizei>(meshVertices.size() / 3);
    CreateMeshBuffers(objectMesh.objectVAO, objectMesh.objectVBO, meshVertices.data(),
                      meshVertices.size());
}

void DestroyObjectRenderingResources()
{
    if (objectMesh.objectVAO != 0)
    {
        glDeleteVertexArrays(1, &objectMesh.objectVAO);
        objectMesh.objectVAO = 0;
    }
    if (objectMesh.objectVBO != 0)
    {
        glDeleteBuffers(1, &objectMesh.objectVBO);
        objectMesh.objectVBO = 0;
    }
    objectMesh.vertexCount = 0;
}

std::vector<glm::vec4> CreateBaseGridGPU()
{
    std::vector<float> gridVertices = CreateGridVertices(gridSize, gridDivisions);
    const size_t nodeCount = gridVertices.size() / 3;
    std::vector<glm::vec4> gpuGridVertices;
    gpuGridVertices.reserve(nodeCount);
    for (size_t i = 0; i < nodeCount; ++i)
    {
        gpuGridVertices.emplace_back(gridVertices[i * 3], gridVertices[i * 3 + 1],
                                     gridVertices[i * 3 + 2], 1.0f);
    }
    return gpuGridVertices;
}

size_t CalculateObjectStateBufferCapacity(size_t requiredCount)
{
    if (requiredCount == 0)
    {
        return 0;
    }
    // Start with a minimum capacity of 256 and double it until it meets or exceeds the required
    // count.
    size_t capacity = (objectStateCapacity == 0) ? 256 : objectStateCapacity;
    // Ensure the capacity is at least as large as the required count.
    while (capacity < requiredCount)
    {
        if (capacity > std::numeric_limits<size_t>::max() / 2)
        {
            throw std::length_error("Object state capacity exceeds addressable memory");
        }
        capacity *= 2;
    }
    return capacity;
}

void ManageObjectStateBufferCapacity(size_t objectCount)
{
    constexpr size_t kMinimumObjectStateCapacity = 256;
    size_t newCapacity = objectStateCapacity;

    if (objectCount > objectStateCapacity)
    {
        newCapacity = CalculateObjectStateBufferCapacity(objectCount);
    }
    else if (objectStateCapacity > kMinimumObjectStateCapacity &&
             objectCount <= objectStateCapacity / 4)
    {
        newCapacity = objectStateCapacity / 2;
        if (newCapacity < kMinimumObjectStateCapacity)
        {
            newCapacity = kMinimumObjectStateCapacity;
        }
    }

    if (newCapacity == objectStateCapacity)
    {
        return;
    }

    const size_t newNodeCapacity = CalculateOctreeNodeBufferCapacity(newCapacity);
    ValidateOctreeStorageCapacity(newCapacity, newNodeCapacity);
    gpuMemoryManager.WaitForGpuCompletion();
    gpuMemoryManager.Resize(BufferRole::CurrentState, newCapacity);
    gpuMemoryManager.Resize(BufferRole::NextState, newCapacity);
    gpuMemoryManager.Resize(BufferRole::ObjectPhysical, newCapacity);
    gpuMemoryManager.Resize(BufferRole::ObjectDerived, newCapacity);
    gpuMemoryManager.Resize(BufferRole::ObjectControl, newCapacity);
    gpuMemoryManager.Resize(BufferRole::ObjectAcceleration, newCapacity);
    gpuMemoryManager.Resize(BufferRole::ObjectRender, newCapacity);
    gpuMemoryManager.Resize(BufferRole::ObjectCollision, newCapacity);
    gpuMemoryManager.Resize(BufferRole::ObjectIndexList, RootIndexCapacity(newCapacity));
    gpuMemoryManager.Resize(BufferRole::ObjectLeafIndex, newCapacity);
    gpuMemoryManager.Resize(BufferRole::OctreeNodes, newNodeCapacity);
    gpuMemoryManager.Resize(BufferRole::MassField, newNodeCapacity);
    gpuMemoryManager.Resize(BufferRole::TemporaryStorage, ScratchWords(newNodeCapacity));

    gpuMemoryManager.Get(BufferRole::ObjectIndexList).SetLogicalCount(0);
    gpuMemoryManager.Get(BufferRole::ObjectLeafIndex).SetLogicalCount(0);
    gpuMemoryManager.Get(BufferRole::OctreeNodes).SetLogicalCount(0);
    gpuMemoryManager.Get(BufferRole::MassField).SetLogicalCount(0);
    gpuMemoryManager.Get(BufferRole::TemporaryStorage).SetLogicalCount(0);
    ResetOctreeMetadata();
    ValidateOctreeBindings();

    objectStateCapacity = newCapacity;
}

void objectGpuState(size_t firstObject, size_t objectCount)
{
    if (firstObject > objectCount || objectCount > objs.size() || objectCount > objectStateCapacity)
    {
        throw std::out_of_range("Object materialization range exceeds available objects/capacity");
    }

    gpuMemoryManager.WaitForGpuCompletion();
    auto *state = gpuMemoryManager.Get(BufferRole::CurrentState).MappedPtr<GpuObjectState>();
    auto *physical =
        gpuMemoryManager.Get(BufferRole::ObjectPhysical).MappedPtr<GpuObjectPhysical>();
    auto *derived = gpuMemoryManager.Get(BufferRole::ObjectDerived).MappedPtr<GpuObjectDerived>();
    auto *control = gpuMemoryManager.Get(BufferRole::ObjectControl).MappedPtr<GpuObjectControl>();
    auto *render = gpuMemoryManager.Get(BufferRole::ObjectRender).MappedPtr<GpuObjectRender>();
    auto *collisions =
        gpuMemoryManager.Get(BufferRole::ObjectCollision).MappedPtr<GpuObjectCollision>();
    if (state == nullptr || physical == nullptr || derived == nullptr || control == nullptr ||
        render == nullptr || collisions == nullptr)
    {
        throw std::runtime_error("CPU-facing object buffers must be persistently mapped");
    }

    std::vector<GpuObjectState> nextStates;
    std::vector<GpuObjectAcceleration> zeroAccelerations;
    std::vector<GpuObjectCollision> zeroCollisions;
    nextStates.reserve(objectCount - firstObject);
    zeroAccelerations.assign(objectCount - firstObject, GpuObjectAcceleration{glm::vec4(0.0f)});
    zeroCollisions.assign(objectCount - firstObject, GpuObjectCollision{0});
    for (size_t i = firstObject; i < objectCount; ++i)
    {
        Object &object = objs[i];
        object.gpuStateIndex = i;
        const GpuObjectState initialState = {glm::dvec4(object.GetPosition(), 0.0f),
                                             glm::dvec4(object.velocity, 0.0f)};
        state[i] = initialState;
        physical[i] = {glm::dvec4(object.mass, object.density, 0.0f, 0.0f)};
        derived[i] = {glm::dvec4(object.radius, object.rs, 0.0f, 0.0f)};
        control[i] = {static_cast<std::uint32_t>(object.initializing),
                      static_cast<std::uint32_t>(object.launched),
                      static_cast<std::uint32_t>(object.target), object.id};
        render[i] = {object.color};
        nextStates.push_back(initialState);
    }

    if (!nextStates.empty())
    {
        const std::size_t byteOffset = firstObject * sizeof(GpuObjectState);
        gpuMemoryManager.Upload(BufferRole::NextState, nextStates.data(),
                                nextStates.size() * sizeof(GpuObjectState), objectCount,
                                byteOffset);
        gpuMemoryManager.Upload(BufferRole::ObjectAcceleration, zeroAccelerations.data(),
                                zeroAccelerations.size() * sizeof(GpuObjectAcceleration),
                                objectCount, firstObject * sizeof(GpuObjectAcceleration));
        gpuMemoryManager.Upload(BufferRole::ObjectCollision, zeroCollisions.data(),
                                zeroCollisions.size() * sizeof(GpuObjectCollision), objectCount,
                                firstObject * sizeof(GpuObjectCollision));
    }

    for (BufferRole role :
         {BufferRole::CurrentState, BufferRole::ObjectPhysical, BufferRole::ObjectDerived,
          BufferRole::ObjectControl, BufferRole::ObjectAcceleration, BufferRole::ObjectRender})
    {
        gpuMemoryManager.Get(role).SetLogicalCount(objectCount);
    }
    gpuMemoryManager.Get(BufferRole::ObjectCollision).SetLogicalCount(objectCount);
    gpuMemoryManager.Get(BufferRole::NextState).SetLogicalCount(objectCount);
}

void SynchronizeObjectStateBuffers(size_t &objectCount, size_t newObjectCount)
{
    const size_t firstChangedObject = newObjectCount > objectCount ? objectCount : newObjectCount;
    objectCount = newObjectCount;
    ManageObjectStateBufferCapacity(objectCount);
    objectGpuState(firstChangedObject, objectCount);
}

void SynchronizeObjectGpuProperties(size_t objectIndex)
{
    if (objectIndex >= objs.size() || !gpuMemoryManager.Contains(BufferRole::ObjectControl) ||
        objectIndex >= gpuMemoryManager.Get(BufferRole::ObjectControl).LogicalCount())
    {
        return;
    }

    auto *physical =
        gpuMemoryManager.Get(BufferRole::ObjectPhysical).MappedPtr<GpuObjectPhysical>();
    auto *derived = gpuMemoryManager.Get(BufferRole::ObjectDerived).MappedPtr<GpuObjectDerived>();
    auto *control = gpuMemoryManager.Get(BufferRole::ObjectControl).MappedPtr<GpuObjectControl>();
    auto *render = gpuMemoryManager.Get(BufferRole::ObjectRender).MappedPtr<GpuObjectRender>();
    if (physical == nullptr || derived == nullptr || control == nullptr || render == nullptr)
    {
        throw std::runtime_error("CPU-facing object buffers must be persistently mapped");
    }

    const Object &object = objs[objectIndex];
    const glm::dvec4 massDensity(object.mass, object.density, 0.0f, 0.0f);
    const glm::dvec4 radiusRs(object.radius, object.rs, 0.0f, 0.0f);
    const GpuObjectControl objectControl = {static_cast<std::uint32_t>(object.initializing),
                                            static_cast<std::uint32_t>(object.launched),
                                            static_cast<std::uint32_t>(object.target), object.id};
    const bool physicalChanged = !IsSameVec4(physical[objectIndex].massDensity, massDensity);
    const bool derivedChanged = !IsSameVec4(derived[objectIndex].radiusRs, radiusRs);
    const bool controlChanged = control[objectIndex].initializing != objectControl.initializing ||
                                control[objectIndex].launched != objectControl.launched ||
                                control[objectIndex].target != objectControl.target ||
                                control[objectIndex].id != objectControl.id;
    const bool renderChanged = !IsSameVec4(render[objectIndex].color, object.color);
    if (!physicalChanged && !derivedChanged && !controlChanged && !renderChanged)
    {
        return;
    }

    gpuMemoryManager.WaitForGpuCompletion();
    if (physicalChanged)
    {
        physical[objectIndex].massDensity = massDensity;
    }
    if (derivedChanged)
    {
        derived[objectIndex].radiusRs = radiusRs;
    }
    if (controlChanged)
    {
        control[objectIndex] = objectControl;
    }
    if (renderChanged)
    {
        render[objectIndex].color = object.color;
    }
}

void UploadInitializingObjectState(size_t objectIndex)
{
    if (objectIndex >= objs.size() || !objs[objectIndex].initializing ||
        !gpuMemoryManager.Contains(BufferRole::CurrentState) ||
        objectIndex >= gpuMemoryManager.Get(BufferRole::CurrentState).LogicalCount())
    {
        return;
    }

    gpuMemoryManager.WaitForGpuCompletion();
    const Object &object = objs[objectIndex];
    const GpuObjectState state = {glm::dvec4(object.GetPosition(), 0.0f),
                                  glm::dvec4(object.velocity, 0.0f)};
    const size_t logicalCount = objs.size();
    const size_t byteOffset = objectIndex * sizeof(GpuObjectState);
    gpuMemoryManager.Upload(BufferRole::CurrentState, &state, sizeof(state), logicalCount,
                            byteOffset);
    gpuMemoryManager.Upload(BufferRole::NextState, &state, sizeof(state), logicalCount, byteOffset);
}

void InitializeGridRenderingResources(const std::vector<glm::vec4> &gridVertices,
                                      const std::vector<unsigned int> &gridIndices)
{
    // The grid VAO sources its vertices directly from the DeformedGrid buffer written by
    // grid.comp, so ComputePipeline() must have created DeformedGrid before this is called.
    const GpuBuffer &deformedGrid = gpuMemoryManager.Get(BufferRole::DeformedGrid);
    if (deformedGrid.Capacity() < gridVertices.size())
    {
        throw std::length_error("DeformedGrid capacity is smaller than the grid node count");
    }

    gridNodeCount = gridVertices.size();
    gridIndexCount = gridIndices.size();

    glGenVertexArrays(1, &gridVAO);
    glGenBuffers(1, &gridEBO);
    glBindVertexArray(gridVAO);
    glBindBuffer(GL_ARRAY_BUFFER, deformedGrid.Handle());
    // location 0, 3 positions, type float, not normalized, stride is size of glm::vec4, offset is 0
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(glm::vec4), nullptr);
    glEnableVertexAttribArray(0);
    // Bind the EBO and upload the index data
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gridEBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, gridIndices.size() * sizeof(unsigned int),
                 gridIndices.data(), GL_STATIC_DRAW);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void ComputePipeline(const std::vector<glm::vec4> &gridVertices)
{
    GLint maxStorageBufferBindings = 0;
    GLint maxComputeStorageBlocks = 0;
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxStorageBufferBindings);
    glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &maxComputeStorageBlocks);
    if (maxStorageBufferBindings <= static_cast<GLint>(BindingFor(BufferRole::ObjectCollision)))
    {
        throw std::runtime_error("OpenGL does not provide SSBO binding 15 for ObjectCollision");
    }
    if (maxComputeStorageBlocks < 8)
    {
        throw std::runtime_error(
            "OpenGL does not provide enough compute SSBO blocks for Barnes-Hut traversal");
    }

    objectStateCapacity = CalculateObjectStateBufferCapacity(objs.size());
    if (objectStateCapacity == 0)
    {
        objectStateCapacity = 256;
    }
    const size_t octreeNodeCapacity = CalculateOctreeNodeBufferCapacity(objectStateCapacity);
    ValidateOctreeStorageCapacity(objectStateCapacity, octreeNodeCapacity);

    gpuMemoryManager.Create({BufferRole::CurrentState, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::ReadWrite,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectState),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::NextState, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::ReadWrite,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectState),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::ObjectPhysical, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::ReadWrite,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectPhysical),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::ObjectDerived, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::ReadWrite,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectDerived),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::ObjectControl, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::ReadWrite,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectControl),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::ObjectAcceleration, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::Read,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectAcceleration),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::ObjectRender, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::ReadWrite,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectRender),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::ObjectCollision, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::ReadWrite,
                             MappingMode::PersistentCoherent, sizeof(GpuObjectCollision),
                             objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::MassField, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(GpuMassAggregate), octreeNodeCapacity});
    gpuMemoryManager.Create({BufferRole::OctreeNodes, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(GpuOctreeNode), octreeNodeCapacity});
    gpuMemoryManager.Create({BufferRole::ObjectIndexList, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(GpuObjectIndex), RootIndexCapacity(objectStateCapacity)});
    gpuMemoryManager.Create({BufferRole::OctreeMetadata, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(GpuOctreeMetadata), 1});
    gpuMemoryManager.Create({BufferRole::ObjectLeafIndex, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(GpuObjectIndex), objectStateCapacity});
    gpuMemoryManager.Create({BufferRole::TemporaryStorage, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(std::uint32_t), ScratchWords(octreeNodeCapacity)});
    ResetOctreeMetadata();
    ValidateOctreeBindings();
    InitializeBoundsVariants();
    gpuMemoryManager.Create({BufferRole::BaseGrid, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(glm::vec4), gridVertices.size()});
    gpuMemoryManager.Upload(BufferRole::BaseGrid, gridVertices.data(),
                            gridVertices.size() * sizeof(glm::vec4), gridVertices.size());
    gpuMemoryManager.Create({BufferRole::DeformedGrid, GL_SHADER_STORAGE_BUFFER,
                             GpuStorageMode::GpuResident, CpuAccess::None, MappingMode::None,
                             sizeof(glm::vec4), gridVertices.size()});
}

namespace
{
template <typename T> std::vector<T> ReadOctreeBuffer(BufferRole role, std::size_t count)
{
    const GpuBuffer &buffer = gpuMemoryManager.Get(role);
    if (count > buffer.Capacity() || count > std::numeric_limits<std::size_t>::max() / sizeof(T))
    {
        throw std::runtime_error("Octree debug readback exceeds buffer capacity");
    }

    std::vector<T> result(count);
    if (!result.empty())
    {
        glBindBuffer(GL_COPY_READ_BUFFER, buffer.Handle());
        glGetBufferSubData(GL_COPY_READ_BUFFER, 0,
                           static_cast<GLsizeiptr>(result.size() * sizeof(T)), result.data());
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
    }
    return result;
}

#if defined(_DEBUG) || !defined(NDEBUG)
void ValidatePoolDebug(const GpuOctreeMetadata &metadata)
{
    const auto &scratch = gpuMemoryManager.Get(BufferRole::TemporaryStorage);
    GpuPoolHeader pool{};
    glBindBuffer(GL_COPY_READ_BUFFER, scratch.Handle());
    glGetBufferSubData(GL_COPY_READ_BUFFER, kPoolHeaderWord * 4u, sizeof(pool), &pool);
    glBindBuffer(GL_COPY_READ_BUFFER, 0);
    if (pool.nextUnused > metadata.configuration.z || pool.liveCount != metadata.counts.y ||
        pool.liveCount > pool.nextUnused || pool.freeCount != pool.nextUnused - pool.liveCount ||
        (pool.liveCount == 0 ? pool.root != kInvalidOctreeIndex : pool.root >= pool.nextUnused))
        throw std::runtime_error("Invalid persistent node pool counters");

    std::vector<GpuPoolSlot> slots(pool.nextUnused);
    if (!slots.empty())
    {
        glBindBuffer(GL_COPY_READ_BUFFER, scratch.Handle());
        glGetBufferSubData(GL_COPY_READ_BUFFER, kPoolSlotsWord * 4u,
                           slots.size() * sizeof(GpuPoolSlot), slots.data());
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
    }
    std::vector<bool> seen(pool.nextUnused, false);
    auto freeId = pool.freeHead;
    for (std::uint32_t i = 0; i < pool.freeCount; ++i)
    {
        if (freeId >= slots.size() || seen[freeId] || slots[freeId].objectCount != 0u)
            throw std::runtime_error("Invalid pool free list");
        seen[freeId] = true;
        freeId = slots[freeId].nextSibling;
    }
    if (freeId != kInvalidOctreeIndex)
        throw std::runtime_error("Unterminated pool free list");
    if (pool.liveCount == 0u)
        return;
    const auto dense = ReadOctreeBuffer<GpuOctreeNode>(BufferRole::OctreeNodes, pool.liveCount);
    const auto indices =
        ReadOctreeBuffer<GpuObjectIndex>(BufferRole::ObjectIndexList, metadata.counts.x);
    if (dense[0].range.w != pool.root || slots[pool.root].parentIndex != kInvalidOctreeIndex ||
        slots[pool.root].nextSibling != kInvalidOctreeIndex)
        throw std::runtime_error("Pool root mismatch");
    for (const auto &node : dense)
    {
        const auto id = node.range.w;
        if (id >= slots.size() || seen[id] || slots[id].objectCount != node.range.y ||
            node.range.y == 0u || node.links.x > dense.size() ||
            node.links.y > dense.size() - node.links.x)
            throw std::runtime_error("Invalid dense-to-pool mapping");
        seen[id] = true;
        const auto &slot = slots[id];
        if (node.links.y == 0u && node.range.y == 1u &&
            (node.range.x >= indices.size() || slot.objectIndex != indices[node.range.x]))
            throw std::runtime_error("Pool leaf object mismatch");
        auto child = slot.firstChild;
        std::uint32_t rank = 0;
        for (std::uint32_t oct = 0; oct < 8u; ++oct)
        {
            if ((node.links.z & (1u << oct)) == 0u)
                continue;
            if (rank >= node.links.y || child >= slots.size() ||
                dense[node.links.x + rank].range.w != child || slots[child].parentIndex != id ||
                slots[child].octant != oct)
                throw std::runtime_error("Pool parent or child mismatch");
            ++rank;
            child = slots[child].nextSibling;
        }
        if (child != kInvalidOctreeIndex || rank != node.links.y)
            throw std::runtime_error("Invalid pool sibling chain");
    }
}

void ValidateOctreeDebug(std::size_t objectCount)
{
    const GpuBuffer &metadataBuffer = gpuMemoryManager.Get(BufferRole::OctreeMetadata);
    GpuOctreeMetadata metadata{};
    glBindBuffer(GL_COPY_READ_BUFFER, metadataBuffer.Handle());
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof(metadata), &metadata);
    glBindBuffer(GL_COPY_READ_BUFFER, 0);

    const auto *controls =
        gpuMemoryManager.Get(BufferRole::ObjectControl).MappedPtr<GpuObjectControl>();
    const auto *states = gpuMemoryManager.Get(BufferRole::CurrentState).MappedPtr<GpuObjectState>();
    if (controls == nullptr || states == nullptr)
    {
        throw std::runtime_error("Object buffers are unavailable for Octree validation");
    }

    std::vector<std::uint8_t> activeObjects(objectCount, 0u);
    std::size_t expectedActiveCount = 0;
    for (std::size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
    {
        if (controls[objectIndex].initializing == 0u)
        {
            activeObjects[objectIndex] = 1u;
            ++expectedActiveCount;
        }
    }

    const auto status = static_cast<GpuOctreeBuildStatus>(metadata.configuration.w);
    if (metadata.counts.x != expectedActiveCount)
    {
        throw std::runtime_error("Octree active-object count " + std::to_string(metadata.counts.x) +
                                 " does not match " + std::to_string(expectedActiveCount) +
                                 " active objects in ObjectControl; build status=" +
                                 std::to_string(metadata.configuration.w) + ", rootMin=(" +
                                 std::to_string(metadata.rootBoundsMinDiameter.x) + "," +
                                 std::to_string(metadata.rootBoundsMinDiameter.y) + "," +
                                 std::to_string(metadata.rootBoundsMinDiameter.z) +
                                 "), side=" + std::to_string(metadata.rootBoundsMinDiameter.w) +
                                 ", rootMax=(" + std::to_string(metadata.rootBoundsMax.x) + "," +
                                 std::to_string(metadata.rootBoundsMax.y) + "," +
                                 std::to_string(metadata.rootBoundsMax.z) + ")");
    }
    if (status == GpuOctreeBuildStatus::Valid || status == GpuOctreeBuildStatus::Empty)
        ValidatePoolDebug(metadata);
    if (expectedActiveCount == 0)
    {
        if (status != GpuOctreeBuildStatus::Empty || metadata.counts.y != 0u ||
            metadata.counts.z != 0u || metadata.counts.w != kInvalidOctreeIndex)
        {
            throw std::runtime_error("Empty Octree metadata is inconsistent");
        }
        return;
    }
    if (status != GpuOctreeBuildStatus::Valid || metadata.counts.w != 0u ||
        metadata.counts.y == 0u || metadata.counts.y > metadata.configuration.z ||
        metadata.configuration.z != gpuMemoryManager.Get(BufferRole::OctreeNodes).Capacity())
    {
        throw std::runtime_error("GPU Octree construction did not produce a valid tree");
    }

    const std::size_t nodeCount = metadata.counts.y;
    const auto nodes = ReadOctreeBuffer<GpuOctreeNode>(BufferRole::OctreeNodes, nodeCount);
    const auto objectIndices =
        ReadOctreeBuffer<GpuObjectIndex>(BufferRole::ObjectIndexList, expectedActiveCount);
    const auto objectLeafIndices = ReadOctreeBuffer<GpuObjectIndex>(
        BufferRole::ObjectLeafIndex, gpuMemoryManager.Get(BufferRole::ObjectLeafIndex).Capacity());
    std::vector<std::uint8_t> objectOccurrences(objectCount, 0u);
    std::vector<std::uint8_t> occupiedIndexSlots(expectedActiveCount, 0u);
    std::size_t leafCount = 0;

    for (std::size_t nodeIndex = 0; nodeIndex < nodeCount; ++nodeIndex)
    {
        const GpuOctreeNode &node = nodes[nodeIndex];
        if ((node.links.w & kOctreeNodeFlagOccupied) == 0u ||
            node.range.z > metadata.configuration.x || !(node.boundsMinDiameter.w > 0.0f) ||
            !std::isfinite(node.boundsMinDiameter.w))
        {
            throw std::runtime_error("Octree contains an uninitialized or invalid node");
        }

        if ((node.links.w & kOctreeNodeFlagLeaf) != 0u)
        {
            ++leafCount;
            if (node.links.x != 0u || node.links.y != 0u || node.links.z != 0u ||
                node.range.x > expectedActiveCount ||
                node.range.y > expectedActiveCount - node.range.x)
            {
                throw std::runtime_error("Octree leaf has invalid child links or object range");
            }
            for (std::uint32_t offset = 0; offset < node.range.y; ++offset)
            {
                const std::size_t listIndex = node.range.x + offset;
                const GpuObjectIndex objectIndex = objectIndices[listIndex];
                if (listIndex >= occupiedIndexSlots.size() || occupiedIndexSlots[listIndex] != 0u ||
                    objectIndex >= objectCount || activeObjects[objectIndex] == 0u ||
                    objectOccurrences[objectIndex] != 0u ||
                    objectLeafIndices[objectIndex] != nodeIndex)
                {
                    throw std::runtime_error("Octree leaf contains an invalid or duplicate object");
                }
                const glm::dvec3 position = states[objectIndex].position;
                const glm::dvec3 boundsMin = node.boundsMinDiameter;
                const glm::dvec3 boundsMax = node.boundsMax;
                const double boundsTolerance = std::max(node.boundsMinDiameter.w * 1.0e-5, 1.0e-4);
                if (glm::any(glm::lessThan(position, boundsMin - boundsTolerance)) ||
                    glm::any(glm::greaterThan(position, boundsMax + boundsTolerance)))
                {
                    throw std::runtime_error("Octree leaf bounds do not contain their objects");
                }
                occupiedIndexSlots[listIndex] = 1u;
                objectOccurrences[objectIndex] = 1u;
            }
            continue;
        }

        std::uint32_t mask = node.links.z;
        std::uint32_t maskChildCount = 0u;
        while (mask != 0u)
        {
            maskChildCount += mask & 1u;
            mask >>= 1u;
        }
        if ((node.links.z & 0xFFFFFF00u) != 0u || node.links.y != maskChildCount ||
            node.links.y == 0u || node.links.x > nodeCount ||
            node.links.y > nodeCount - node.links.x)
        {
            throw std::runtime_error("Octree internal node has invalid child links");
        }

        std::uint32_t childRank = 0u;
        for (std::uint32_t octant = 0; octant < kOctreeBranchFactor; ++octant)
        {
            if ((node.links.z & (1u << octant)) == 0u)
            {
                continue;
            }
            const GpuOctreeNode &child = nodes[node.links.x + childRank];
            if ((child.links.w & kOctreeNodeFlagOccupied) == 0u ||
                child.range.z != node.range.z + 1u)
            {
                throw std::runtime_error(
                    "Octree child range is not contiguous or depth is invalid");
            }

            const double childSide = node.boundsMinDiameter.w * 0.5;
            glm::dvec3 expectedChildMin = node.boundsMinDiameter;
            if ((octant & 1u) != 0u)
            {
                expectedChildMin.x += childSide;
            }
            if ((octant & 2u) != 0u)
            {
                expectedChildMin.y += childSide;
            }
            if ((octant & 4u) != 0u)
            {
                expectedChildMin.z += childSide;
            }
            const glm::dvec3 childMin = child.boundsMinDiameter;
            const double boundsTolerance = std::max(childSide * 1.0e-5, 1.0e-4);
            if (std::abs(child.boundsMinDiameter.w - childSide) > boundsTolerance ||
                glm::any(glm::greaterThan(glm::abs(childMin - expectedChildMin),
                                          glm::dvec3(boundsTolerance))))
            {
                throw std::runtime_error("Octree child bounds do not match its octant");
            }
            ++childRank;
        }
    }

    if (leafCount != metadata.counts.z ||
        std::find(occupiedIndexSlots.begin(), occupiedIndexSlots.end(), 0u) !=
            occupiedIndexSlots.end())
    {
        throw std::runtime_error("Octree leaf ranges do not cover the active object index list");
    }
    for (std::size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
    {
        if (objectOccurrences[objectIndex] != activeObjects[objectIndex] ||
            (activeObjects[objectIndex] == 0u &&
             objectLeafIndices[objectIndex] != kInvalidOctreeIndex))
        {
            throw std::runtime_error("Octree lost or duplicated an active object");
        }
    }
}
#endif

GpuOctreeMetadata ReadOctreeMetadata()
{
    const GpuBuffer &metadataBuffer = gpuMemoryManager.Get(BufferRole::OctreeMetadata);
    GpuOctreeMetadata metadata{};
    glBindBuffer(GL_COPY_READ_BUFFER, metadataBuffer.Handle());
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof(metadata), &metadata);
    glBindBuffer(GL_COPY_READ_BUFFER, 0);
    return metadata;
}

} // namespace

MassAggregationValidation ValidateMassAggregation(std::size_t objectCount)
{
    const GpuOctreeMetadata metadata = ReadOctreeMetadata();
    const auto status = static_cast<GpuOctreeBuildStatus>(metadata.configuration.w);
    const auto *controls =
        gpuMemoryManager.Get(BufferRole::ObjectControl).MappedPtr<GpuObjectControl>();
    const auto *states = gpuMemoryManager.Get(BufferRole::CurrentState).MappedPtr<GpuObjectState>();
    const auto *physical =
        gpuMemoryManager.Get(BufferRole::ObjectPhysical).MappedPtr<GpuObjectPhysical>();
    if (controls == nullptr || states == nullptr || physical == nullptr)
    {
        throw std::runtime_error("Object buffers are unavailable for mass validation");
    }

    std::size_t expectedActiveCount = 0;
    double expectedTotalMass = 0.0;
    std::unordered_map<std::uint32_t, std::size_t> objectIndexById;
    std::vector<std::uint32_t> activeObjectIds;
    objectIndexById.reserve(objectCount);
    activeObjectIds.reserve(objectCount);
    for (std::size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
    {
        const std::uint32_t objectId = controls[objectIndex].id;
        if (objectId == kInvalidObjectId || !objectIndexById.emplace(objectId, objectIndex).second)
        {
            throw std::runtime_error("Mass validation found an invalid or duplicate object ID");
        }
        if (controls[objectIndex].initializing != 0u)
        {
            continue;
        }
        activeObjectIds.push_back(objectId);
        ++expectedActiveCount;
    }
    std::sort(activeObjectIds.begin(), activeObjectIds.end());
    for (const std::uint32_t objectId : activeObjectIds)
    {
        const std::size_t objectIndex = objectIndexById.at(objectId);
        const double mass = physical[objectIndex].massDensity.x;
        const glm::dvec3 position = states[objectIndex].position;
        if (!std::isfinite(mass) || !std::isfinite(position.x) || !std::isfinite(position.y) ||
            !std::isfinite(position.z))
        {
            throw std::runtime_error("Mass validation found non-finite active-object input");
        }
        expectedTotalMass += mass;
    }

    if (metadata.counts.x != expectedActiveCount)
    {
        throw std::runtime_error("Mass aggregation active-object count differs from ObjectControl");
    }
    if (expectedActiveCount == 0)
    {
        if (status != GpuOctreeBuildStatus::Empty || metadata.counts.y != 0u)
        {
            throw std::runtime_error("Mass aggregation did not preserve the empty-tree status");
        }
        const GpuMassAggregate emptyAggregate =
            ReadOctreeBuffer<GpuMassAggregate>(BufferRole::MassField, 1).front();
        if (emptyAggregate.centerMass.x != 0.0f || emptyAggregate.centerMass.y != 0.0f ||
            emptyAggregate.centerMass.z != 0.0f || emptyAggregate.centerMass.w != 0.0f)
        {
            throw std::runtime_error("Empty Octree produced a non-zero mass aggregate");
        }
        return {};
    }
    if (status != GpuOctreeBuildStatus::Valid || metadata.counts.y == 0u ||
        metadata.counts.w >= metadata.counts.y)
    {
        throw std::runtime_error("Mass aggregation did not produce a valid root aggregate");
    }

    const std::size_t nodeCount = metadata.counts.y;
    const std::size_t rootIndex = metadata.counts.w;
    const auto nodes = ReadOctreeBuffer<GpuOctreeNode>(BufferRole::OctreeNodes, nodeCount);
    const auto objectIndices =
        ReadOctreeBuffer<GpuObjectIndex>(BufferRole::ObjectIndexList, expectedActiveCount);
    const auto aggregates = ReadOctreeBuffer<GpuMassAggregate>(BufferRole::MassField, nodeCount);
    std::unordered_set<std::uint32_t> visitedObjectIds;
    visitedObjectIds.reserve(expectedActiveCount);
    std::vector<std::size_t> parents(nodeCount, std::numeric_limits<std::size_t>::max());
    std::vector<double> referenceMasses(nodeCount, 0.0);
    std::vector<glm::dvec3> referenceCenters(nodeCount, glm::dvec3(0.0));
    MassAggregationValidation result;
    result.activeObjectCount = expectedActiveCount;
    result.nodes.resize(nodeCount);

    for (std::size_t reverseIndex = 0; reverseIndex < nodeCount; ++reverseIndex)
    {
        const std::size_t nodeIndex = nodeCount - 1 - reverseIndex;
        const GpuOctreeNode &node = nodes[nodeIndex];
        const bool leaf = (node.links.w & kOctreeNodeFlagLeaf) != 0u;
        double massSum = 0.0;
        glm::dvec3 weightedPosition(0.0);
        std::size_t childCount = 0;
        std::size_t nodeObjectCount = 0;

        if (leaf)
        {
            const std::size_t firstObject = node.range.x;
            nodeObjectCount = node.range.y;
            if (firstObject > expectedActiveCount ||
                nodeObjectCount > expectedActiveCount - firstObject)
            {
                throw std::runtime_error("Mass aggregation leaf has an invalid object range");
            }
            ++result.leafCount;
            for (std::size_t offset = 0; offset < nodeObjectCount; ++offset)
            {
                const std::size_t gpuObjectIndex = objectIndices[firstObject + offset];
                if (gpuObjectIndex >= objectCount)
                {
                    throw std::runtime_error(
                        "Mass aggregation lost or duplicated an active object");
                }
                const std::uint32_t objectId = controls[gpuObjectIndex].id;
                const auto referenceObject = objectIndexById.find(objectId);
                if (referenceObject == objectIndexById.end() ||
                    controls[referenceObject->second].initializing != 0u ||
                    !visitedObjectIds.insert(objectId).second)
                {
                    throw std::runtime_error(
                        "Mass aggregation lost or duplicated an active object ID");
                }
                const std::size_t objectIndex = referenceObject->second;
                const double mass = physical[objectIndex].massDensity.x;
                const glm::dvec3 position(states[objectIndex].position);
                massSum += mass;
                weightedPosition += position * mass;
            }
        }
        else
        {
            const std::size_t firstChild = node.links.x;
            childCount = node.links.y;
            if (childCount == 0 || firstChild > nodeCount || childCount > nodeCount - firstChild ||
                firstChild <= nodeIndex)
            {
                throw std::runtime_error("Mass aggregation internal node has invalid child links");
            }
            for (std::size_t offset = 0; offset < childCount; ++offset)
            {
                const std::size_t childIndex = firstChild + offset;
                if (parents[childIndex] != std::numeric_limits<std::size_t>::max())
                {
                    throw std::runtime_error("Octree node is referenced by multiple parents");
                }
                parents[childIndex] = nodeIndex;
                result.nodes[nodeIndex].childIndices.push_back(childIndex);
                massSum += referenceMasses[childIndex];
                weightedPosition += referenceCenters[childIndex] * referenceMasses[childIndex];
            }
        }

        const glm::dvec3 centerOfMass =
            massSum == 0.0 ? glm::dvec3(0.0) : weightedPosition / massSum;
        referenceMasses[nodeIndex] = massSum;
        referenceCenters[nodeIndex] = centerOfMass;

        const glm::dvec4 gpuAggregate = aggregates[nodeIndex].centerMass;
        if (!std::isfinite(gpuAggregate.x) || !std::isfinite(gpuAggregate.y) ||
            !std::isfinite(gpuAggregate.z) || !std::isfinite(gpuAggregate.w))
        {
            throw std::runtime_error("Mass aggregation produced a non-finite node aggregate");
        }

        // const glm::vec3 referenceCenterFloat(centerOfMass);
        // if (!IsNearlyEqual(gpuAggregate.w, static_cast<float>(massSum)) ||
        //     !IsNearlyEqual(gpuAggregate.x, referenceCenterFloat.x) ||
        //     !IsNearlyEqual(gpuAggregate.y, referenceCenterFloat.y) ||
        //     !IsNearlyEqual(gpuAggregate.z, referenceCenterFloat.z))
        // {
        //     throw std::runtime_error("GPU mass or center of mass differs at Octree node " +
        //                              std::to_string(nodeIndex));
        // }

        if (!IsNearlyEqual(gpuAggregate.w, massSum) ||
            !IsNearlyEqual(gpuAggregate.x, centerOfMass.x) ||
            !IsNearlyEqual(gpuAggregate.y, centerOfMass.y) ||
            !IsNearlyEqual(gpuAggregate.z, centerOfMass.z))

        {
            throw std::runtime_error("GPU mass or center of mass differs at Octree node " +
                                     std::to_string(nodeIndex));
        }

        MassAggregationNodeResult &nodeResult = result.nodes[nodeIndex];
        nodeResult.nodeIndex = nodeIndex;
        nodeResult.parentIndex = parents[nodeIndex];
        nodeResult.leaf = leaf;
        nodeResult.childCount = childCount;
        nodeResult.objectCount = nodeObjectCount;
        nodeResult.massGpu = gpuAggregate.w;
        nodeResult.massReference = massSum;
        nodeResult.massAbsoluteError = std::abs(nodeResult.massGpu - massSum);
        nodeResult.comGpu = glm::dvec3(gpuAggregate);
        nodeResult.comReference = centerOfMass;
        nodeResult.comAbsoluteError = glm::length(nodeResult.comGpu - centerOfMass);
    }

    if (parents[rootIndex] != std::numeric_limits<std::size_t>::max())
    {
        throw std::runtime_error("Octree root is referenced as a child");
    }
    for (std::size_t nodeIndex = 0; nodeIndex < nodeCount; ++nodeIndex)
    {
        if (nodeIndex != rootIndex && parents[nodeIndex] == std::numeric_limits<std::size_t>::max())
        {
            throw std::runtime_error("Octree contains a node unreachable from its root");
        }
        result.nodes[nodeIndex].parentIndex = parents[nodeIndex];
    }
    if (visitedObjectIds.size() != activeObjectIds.size())
    {
        throw std::runtime_error("Octree object partition does not match active object IDs");
    }
    // if (!IsNearlyEqual(static_cast<float>(referenceMasses[rootIndex]),
    //                    static_cast<float>(expectedTotalMass)))
    if (!IsNearlyEqual(referenceMasses[rootIndex], expectedTotalMass))
    {
        throw std::runtime_error("Octree root reference mass differs from total object mass");
    }

    const MassAggregationNodeResult &root = result.nodes[rootIndex];
    result.rootMassError = root.massAbsoluteError;
    result.rootComError = root.comAbsoluteError;
    return result;
}

namespace
{
#if defined(_DEBUG) || !defined(NDEBUG)

void ValidateBarnesHutDebug(std::size_t objectCount)
{
    const GpuOctreeMetadata metadata = ReadOctreeMetadata();
    const auto status = static_cast<GpuOctreeBuildStatus>(metadata.configuration.w);
    if (status != GpuOctreeBuildStatus::Valid && status != GpuOctreeBuildStatus::Empty)
    {
        throw std::runtime_error("Barnes-Hut traversal failed; metadata status=" +
                                 std::to_string(metadata.configuration.w));
    }

    const auto *controls =
        gpuMemoryManager.Get(BufferRole::ObjectControl).MappedPtr<GpuObjectControl>();
    const auto *accelerations =
        gpuMemoryManager.Get(BufferRole::ObjectAcceleration).MappedPtr<GpuObjectAcceleration>();
    if (controls == nullptr || accelerations == nullptr)
    {
        throw std::runtime_error("Object buffers are unavailable for Barnes-Hut validation");
    }

    for (std::size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
    {
        const glm::dvec4 &acceleration = accelerations[objectIndex].acceleration;
        if (!std::isfinite(acceleration.x) || !std::isfinite(acceleration.y) ||
            !std::isfinite(acceleration.z))
        {
            throw std::runtime_error("Barnes-Hut produced a non-finite object acceleration");
        }
        if (controls[objectIndex].initializing != 0u &&
            (acceleration.x != 0.0f || acceleration.y != 0.0f || acceleration.z != 0.0f))
        {
            throw std::runtime_error("Barnes-Hut assigned acceleration to an initializing object");
        }
    }
}

void ValidateCollisionDebug(std::size_t objectCount)
{
    const auto *controls =
        gpuMemoryManager.Get(BufferRole::ObjectControl).MappedPtr<GpuObjectControl>();
    const auto *states = gpuMemoryManager.Get(BufferRole::CurrentState).MappedPtr<GpuObjectState>();
    const auto *derived =
        gpuMemoryManager.Get(BufferRole::ObjectDerived).MappedPtr<GpuObjectDerived>();
    const auto *collisions =
        gpuMemoryManager.Get(BufferRole::ObjectCollision).MappedPtr<GpuObjectCollision>();
    if (controls == nullptr || states == nullptr || derived == nullptr || collisions == nullptr)
    {
        throw std::runtime_error("Object buffers are unavailable for collision validation");
    }

    for (std::size_t targetIndex = 0; targetIndex < objectCount; ++targetIndex)
    {
        std::uint32_t expectedOverlapCount = 0;
        if (controls[targetIndex].initializing == 0u)
        {
            const glm::dvec3 targetPosition = states[targetIndex].position;
            for (std::size_t sourceIndex = 0; sourceIndex < objectCount; ++sourceIndex)
            {
                if (sourceIndex == targetIndex || controls[sourceIndex].initializing != 0u)
                {
                    continue;
                }
                const double distance =
                    glm::length(glm::dvec3(states[sourceIndex].position) - targetPosition);
                if (distance > 0.0f &&
                    derived[sourceIndex].radiusRs.x + derived[targetIndex].radiusRs.x > distance)
                {
                    ++expectedOverlapCount;
                }
            }
        }
        if (collisions[targetIndex].overlapCount != expectedOverlapCount)
        {
            throw std::runtime_error("Collision pass differs from the direct reference count");
        }
    }
}

void ValidateGridDeformationDebug(std::size_t objectCount, std::size_t gridVertexCount)
{
    const auto *states = gpuMemoryManager.Get(BufferRole::CurrentState).MappedPtr<GpuObjectState>();
    const auto *derived =
        gpuMemoryManager.Get(BufferRole::ObjectDerived).MappedPtr<GpuObjectDerived>();
    if (states == nullptr || derived == nullptr)
    {
        throw std::runtime_error("Object buffers are unavailable for grid validation");
    }

    const auto basePositions = ReadOctreeBuffer<glm::vec4>(BufferRole::BaseGrid, gridVertexCount);
    const auto deformedPositions =
        ReadOctreeBuffer<glm::vec4>(BufferRole::DeformedGrid, gridVertexCount);
    for (std::size_t vertexIndex = 0; vertexIndex < gridVertexCount; ++vertexIndex)
    {
        const glm::dvec3 basePosition = basePositions[vertexIndex];
        double totalDisplacement = 0.0;
        for (std::size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
        {
            const glm::dvec3 objectPosition = states[objectIndex].position;
            const double objectSchwarzschildRadius = derived[objectIndex].radiusRs.y;
            const glm::dvec3 toObject = objectPosition - basePosition;
            double distanceMeters = glm::length(toObject) * 1000.0;
            distanceMeters = std::max(distanceMeters, objectSchwarzschildRadius * 1.0001);
            if (objectSchwarzschildRadius > 0.0f)
            {
                totalDisplacement -= (2.0e11 * objectSchwarzschildRadius) / distanceMeters;
            }
        }

        const glm::vec4 expected(basePosition.x, basePosition.y + totalDisplacement, basePosition.z,
                                 1.0f);
        const glm::vec4 actual = deformedPositions[vertexIndex];
        if (!IsSameVec4(actual, expected))
        {
            throw std::runtime_error(
                "GPU grid deformation differs from the CPU Schwarzschild reference at vertex " +
                std::to_string(vertexIndex));
        }
    }
}
#endif
} // namespace

void RunOctreeConstruction(GLuint boundingBoxShaderProgram, GLuint octreeBuildShaderProgram,
                           const ComputeUniformLocations &locations, size_t objectCount)
{
    const size_t objectCapacity = gpuMemoryManager.Get(BufferRole::CurrentState).Capacity();
    if (objectCount > objectCapacity || objectCount > std::numeric_limits<std::uint32_t>::max() ||
        objectCapacity > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::length_error("Octree object count exceeds its 32-bit GPU index range");
    }
    if (gpuMemoryManager.Get(BufferRole::ObjectIndexList).Capacity() <
        RootIndexCapacity(objectCapacity))
        throw std::length_error("Root partition requires two index regions");
    if (gpuMemoryManager.Get(BufferRole::CurrentState).LogicalCount() < objectCount ||
        gpuMemoryManager.Get(BufferRole::ObjectControl).LogicalCount() < objectCount)
    {
        throw std::runtime_error("Octree input buffers do not contain the requested object range");
    }

    glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
    DispatchBounds(boundingBoxShaderProgram, octreeBuildShaderProgram, locations, static_cast<GLuint>(objectCount),
                   static_cast<GLuint>(objectCapacity));

    DispatchTree(octreeBuildShaderProgram, locations, static_cast<GLuint>(objectCount),
                 static_cast<GLuint>(objectCapacity),
                 gpuMemoryManager.Get(BufferRole::TemporaryStorage).Handle());
    if constexpr (kPrintTreeStats)
    {
        // Diagnostic readback only. Disable for all timed runs.
        std::uint32_t stats[6] = {};
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        const auto &scratch = gpuMemoryManager.Get(BufferRole::TemporaryStorage);
        glBindBuffer(GL_COPY_READ_BUFFER, scratch.Handle());
        glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof(stats), stats);
        GpuPoolHeader pool{};
        glGetBufferSubData(GL_COPY_READ_BUFFER, kPoolHeaderWord * 4u, sizeof(pool), &pool);
        std::cout << "Pool live=" << pool.liveCount << " free=" << pool.freeCount
                  << " next=" << pool.nextUnused << " root=" << pool.root
                  << " updates=" << pool.updates << " publish=" << pool.publish
                  << " splits=" << pool.splits << " merges=" << pool.merges
                  << " expansions=" << pool.expansions << " recycled=" << pool.recycled << '\n';
        std::uint32_t table[kOctreeMaxDepth + 1u][4] = {};
        std::uint32_t wide[kOctreeMaxDepth + 1u] = {};
        glGetBufferSubData(GL_COPY_READ_BUFFER, kLevelBase, sizeof(table), table);
        glGetBufferSubData(GL_COPY_READ_BUFFER, kWideBase, sizeof(wide), wide);
        std::uint32_t jobs[kMassJobs][4] = {};
        glGetBufferSubData(GL_COPY_READ_BUFFER, kMassBase, sizeof(jobs), jobs);
        const auto top = jobs[kOctreeMaxDepth + 1u][0];
        std::cout << "Mass localX=" << SelectOctreeVariant(static_cast<GLuint>(objectCount)).localX
                  << " fusedTop=" << top << '\n';
        for (int d = static_cast<int>(kOctreeMaxDepth); d >= 0; --d)
        {
            const auto width = jobs[d + 1][3] - jobs[d][3];
            if (width != 0u)
                std::cout << "Mass depth=" << d << " nodes=" << width << " groupsX=" << jobs[d][0]
                          << (static_cast<GLuint>(d) <= top ? " fused" : " indirect") << '\n';
        }
        for (GLuint d = 0; d <= kOctreeMaxDepth && table[d][3] != 0u; ++d)
            std::cout << "depth=" << d << " nodes=" << table[d][3] << " wide=" << wide[d]
                      << " groupsX=" << table[d][0] << '\n';
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        std::cout << "Tree rebuild attempts=" << stats[2] << " reuse=" << stats[3]
                  << " reason=" << stats[4] << " compacted=" << stats[5] << '\n';
    }

#if defined(_DEBUG) || !defined(NDEBUG)
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    gpuMemoryManager.WaitForGpuCompletion();
    try
    {
        ValidateOctreeDebug(objectCount);
    }
    catch (const std::exception &error)
    {
        std::cerr << "Octree debug validation failed: " << error.what() << std::endl;
        throw;
    }
#endif
}

void RunMassAggregation(GLuint computeShaderProgram, size_t objectCount, bool validateDebug)
{
    if (objectCount > std::numeric_limits<GLuint>::max())
        throw std::length_error("Mass aggregation object count exceeds GLuint");
    DispatchMass(computeShaderProgram, static_cast<GLuint>(objectCount),
                 gpuMemoryManager.Get(BufferRole::TemporaryStorage).Handle());

#if defined(_DEBUG) || !defined(NDEBUG)
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT);
    gpuMemoryManager.WaitForGpuCompletion();
    if (validateDebug)
    {
        try
        {
            ValidateMassAggregation(objectCount);
        }
        catch (const std::exception &error)
        {
            std::cerr << "Mass aggregation debug validation failed: " << error.what() << std::endl;
            throw;
        }
    }
#else
    (void)objectCount;
    (void)validateDebug;
#endif
}

void RunBarnesHutCompute(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                         size_t objectCount, double epsilon, double theta, double timeStep)
{
    if (objectCount == 0)
    {
        return;
    }
    if (objectCount > std::numeric_limits<GLuint>::max() || !(theta > 0.0) ||
        !std::isfinite(theta) || !(epsilon >= 0.0) || !std::isfinite(epsilon))
    {
        throw std::invalid_argument("Invalid Barnes-Hut object count, theta, or softening value");
    }

    const auto launch = SelectBhLaunch(computeShaderProgram, static_cast<GLuint>(objectCount));
    if constexpr (kPrintTreeStats)
        std::cout << "BH mode=" << (launch.team ? "team" : "dfs") << " N=" << objectCount
                  << " local=" << launch.local.x << 'x' << launch.local.y << 'x' << launch.local.z
                  << " grid=" << launch.grid.x << 'x' << launch.grid.y << 'x' << launch.grid.z
                  << " groups=" << launch.grid.Count() << '\n';
    glUseProgram(launch.program);
    glUniform1ui(locations.barnesHutObjectCount, static_cast<GLuint>(objectCount));
    glUniform1d(locations.barnesHutGravitationalConstant, kGravitationalConstant);
    glUniform1d(locations.barnesHutEpsilon, epsilon);
    glUniform1d(locations.barnesHutTheta, theta);
    glUniform1d(locations.barnesHutDt, timeStep);
    glDispatchCompute(launch.grid.x, launch.grid.y, launch.grid.z);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

#if defined(_DEBUG) || !defined(NDEBUG)
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT);
    gpuMemoryManager.WaitForGpuCompletion();
    try
    {
        ValidateBarnesHutDebug(objectCount);
    }
    catch (const std::exception &error)
    {
        std::cerr << "Barnes-Hut debug validation failed: " << error.what() << std::endl;
        throw;
    }
#endif
}

void RunCollisionCompute(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                         size_t objectCount)
{
    if (objectCount == 0)
    {
        return;
    }
    constexpr GLuint localSizeX = 64;
    const GLuint groupCountX = static_cast<GLuint>((objectCount + localSizeX - 1) / localSizeX);
    glUseProgram(computeShaderProgram);
    glUniform1ui(locations.collisionObjectCount, static_cast<GLuint>(objectCount));
    glDispatchCompute(groupCountX, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

#if defined(_DEBUG) || !defined(NDEBUG)
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT);
    gpuMemoryManager.WaitForGpuCompletion();
    try
    {
        ValidateCollisionDebug(objectCount);
    }
    catch (const std::exception &error)
    {
        std::cerr << "Collision debug validation failed: " << error.what() << std::endl;
        throw;
    }
#endif
}

void RunIntegration(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                    size_t objectCount, bool paused, double timeStep, double epsilon)
{
    if (objectCount == 0)
    {
        return;
    }

    constexpr GLuint localSizeX = 64;
    const GLuint groupCountX = static_cast<GLuint>((objectCount + localSizeX - 1) / localSizeX);
    glUseProgram(computeShaderProgram);
    glUniform1ui(locations.integrateObjectCount, static_cast<GLuint>(objectCount));
    glUniform1ui(locations.integratePaused, static_cast<GLuint>(paused));
    glUniform1d(locations.integrateDt, timeStep);
    glUniform1d(locations.integrateG, kGravitationalConstant);
    glUniform1d(locations.integrateEpsilon, epsilon);
    glDispatchCompute(groupCountX, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void RunObjectStateSync(GLFWwindow *window, size_t &objectCount)
{
    UpdateInitializingObject(window);

    const size_t currentObjectCount = objs.size();
    if (currentObjectCount != objectCount)
    {
        SynchronizeObjectStateBuffers(objectCount, currentObjectCount);
    }
    if (!objs.empty() && objs.back().initializing)
    {
        SynchronizeObjectGpuProperties(objs.size() - 1);
    }
}

void RunBarnesHutStateTransition(GLuint barnesHutShaderProgram, GLuint collisionShaderProgram,
                                 GLuint integrateShaderProgram,
                                 const ComputeUniformLocations &locations, size_t objectCount,
                                 double epsilon, double theta, bool paused, double timeStep,
                                 TrajectoryCsv *trajectory, std::size_t simulationStep,
                                 FramePerformance *timer)
{
    if (objectCount == 0)
    {
        return;
    }

    glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
    using Stage = FramePerformance::GpuStage;
    RunGpuStage(timer, Stage::BarnesHutTraversal,
                [&]
                {
                    RunBarnesHutCompute(barnesHutShaderProgram, locations, objectCount, epsilon,
                                        theta, timeStep);
                });

    if (!paused && trajectory != nullptr)
    {
        gpuMemoryManager.WaitForGpuCompletion();
        const auto &stateBuffer = gpuMemoryManager.Get(BufferRole::CurrentState);
        const auto &physicalBuffer = gpuMemoryManager.Get(BufferRole::ObjectPhysical);
        const auto &accelerationBuffer = gpuMemoryManager.Get(BufferRole::ObjectAcceleration);
        const auto *state = stateBuffer.MappedPtr<GpuObjectState>();
        const auto *physical = physicalBuffer.MappedPtr<GpuObjectPhysical>();
        const auto *acceleration = accelerationBuffer.MappedPtr<GpuObjectAcceleration>();
        if (state == nullptr || physical == nullptr || acceleration == nullptr ||
            stateBuffer.LogicalCount() < objectCount ||
            physicalBuffer.LogicalCount() < objectCount ||
            accelerationBuffer.LogicalCount() < objectCount)
        {
            throw std::runtime_error("GPU buffers are unavailable for trajectory export");
        }
        const double rmsRadius = CalculateRmsRadius(
            objectCount, [&](size_t i) { return glm::dvec3(state[i].position); },
            [&](size_t i) { return physical[i].massDensity.x; });
        for (size_t i = 0; i < objectCount; ++i)
        {
            trajectory->WriteObject(simulationStep, timeStep, i, glm::dvec3(state[i].position),
                                    glm::dvec3(state[i].velocity),
                                    glm::dvec3(acceleration[i].acceleration),
                                    physical[i].massDensity.x, rmsRadius);
        }
        trajectory->FinishStep();
    }
    // RunCollisionCompute(collisionShaderProgram, locations, objectCount);
    // RunIntegration(integrateShaderProgram, locations, objectCount, paused, timeStep, epsilon);

    RunGpuStage(timer, Stage::Collision,
                [&] { RunCollisionCompute(collisionShaderProgram, locations, objectCount); });
    RunGpuStage(timer, Stage::Integration,
                [&]
                {
                    RunIntegration(integrateShaderProgram, locations, objectCount, paused, timeStep,
                                   epsilon);
                });
    gpuMemoryManager.SwapCurrentNext();
}

void RunGridCompute(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                    size_t objectCount)
{
    glUseProgram(computeShaderProgram);
    glUniform1ui(locations.gridObjectCount, static_cast<GLuint>(objectCount));
    const GLuint gridWidth = static_cast<GLuint>(gridDivisions + 1);
    const GLuint gridHeight = static_cast<GLuint>(gridDivisions + 1);
    glUniform1ui(locations.gridWidth, gridWidth);
    glUniform1ui(locations.gridHeight, gridHeight);
    // Round up work group counts
    const GLuint groupCountX = (gridWidth + kGridLocalSizeX - 1) / kGridLocalSizeX;
    const GLuint groupCountY = (gridHeight + kGridLocalSizeY - 1) / kGridLocalSizeY;
    // Dispatch the compute shader with the calculated number of work groups.
    glDispatchCompute(groupCountX, groupCountY, 1);

    // grid.comp writes DeformedGrid as an SSBO; the grid VAO fetches the same buffer as vertex
    // attributes. This barrier orders that compute write -> vertex fetch dependency on the GPU.
    glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);

#if defined(_DEBUG) || !defined(NDEBUG)
    static bool gridValidated = false;
    if (!gridValidated)
    {
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
        gpuMemoryManager.WaitForGpuCompletion();
        try
        {
            ValidateGridDeformationDebug(objectCount,
                                         static_cast<std::size_t>(gridWidth) * gridHeight);
        }
        catch (const std::exception &error)
        {
            std::cerr << "Grid deformation debug validation failed: " << error.what() << std::endl;
            throw;
        }
        gridValidated = true;
    }
#endif
}

void Cleanup(const ShaderPrograms &shaderPrograms)
{
    DestroyObjectRenderingResources();
    glDeleteVertexArrays(1, &gridVAO);
    glDeleteBuffers(1, &gridEBO);
    gpuMemoryManager.Shutdown();
    DestroyBhVariants();
    DestroyBoundsVariants();
    glDeleteProgram(shaderPrograms.gridRendering);
    glDeleteProgram(shaderPrograms.gridCompute);
    glDeleteProgram(shaderPrograms.boundingBoxCompute);
    glDeleteProgram(shaderPrograms.octreeBuildCompute);
    glDeleteProgram(shaderPrograms.massAggregationCompute);
    glDeleteProgram(shaderPrograms.barnesHutCompute);
    glDeleteProgram(shaderPrograms.collisionCompute);
    glDeleteProgram(shaderPrograms.objectRendering);
    glDeleteProgram(shaderPrograms.integrateCompute);

    objs.clear();
    gridVAO = 0;
    gridEBO = 0;
    objectStateCapacity = 0;
    gridNodeCount = 0;
    gridIndexCount = 0;

    glfwTerminate();
}

void BeginFrame() { glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); }

void UpdateInitializingObject(GLFWwindow *window)
{
    if (objs.empty() || !objs.back().initializing)
        return;

    Object &initializingObject = objs.back();
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS)
    {
        initializingObject.mass *= 1.0 + 1.0 * deltaTime;
        initializingObject.rs = (2 * kGravitationalConstant * initializingObject.mass) /
                                (kSpeedOfLight * kSpeedOfLight);
    }

    initializingObject.radius =
        pow((3 * initializingObject.mass / initializingObject.density) / (4 * 3.14159265359),
            1.0 / 3.0) /
        100000.0;
}

void UpdateCamera(const ShaderPrograms &shaderPrograms,
                  const ShaderUniformLocations &uniformLocations, glm::vec3 cameraPosition)
{
    const glm::mat4 view = glm::lookAt(cameraPosition, cameraPosition + cameraFront, cameraUp);

    glUseProgram(shaderPrograms.gridRendering);
    glUniformMatrix4fv(uniformLocations.gridView, 1, GL_FALSE, glm::value_ptr(view));

    glUseProgram(shaderPrograms.objectRendering);
    glUniformMatrix4fv(uniformLocations.objectView, 1, GL_FALSE, glm::value_ptr(view));
}

void KeyCallback(GLFWwindow *window, int key, int scanCode, int action, int mods)
{
    (void)scanCode;
    float cameraSpeed = 1000.0f * deltaTime;
    bool shiftPressed = (mods & GLFW_MOD_SHIFT) != 0;

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPos += cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPos -= cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPos -= cameraSpeed * glm::normalize(glm::cross(cameraFront, cameraUp));
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPos += cameraSpeed * glm::normalize(glm::cross(cameraFront, cameraUp));
    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
        cameraPos += cameraSpeed * cameraUp;
    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS)
        cameraPos -= cameraSpeed * cameraUp;

    if (glfwGetKey(window, GLFW_KEY_K) == GLFW_PRESS)
        pause = true;
    if (glfwGetKey(window, GLFW_KEY_K) == GLFW_RELEASE)
        pause = false;

    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
    {
        // glfwTerminate();
        // glfwWindowShouldClose(window);
        glfwSetWindowShouldClose(window, GLFW_TRUE);
        running = false;
        return;
    }

    if (!objs.empty() && objs.back().initializing)
    {
        Object &lastObj = objs.back();
        bool positionChanged = false;
        if (key == GLFW_KEY_UP && (action == GLFW_PRESS || action == GLFW_REPEAT))
        {
            if (!shiftPressed)
            {
                lastObj.position[1] += 0.5;
            }
            else
            {
                lastObj.position[2] += 0.5;
            }
            positionChanged = true;
        }
        if (key == GLFW_KEY_DOWN && (action == GLFW_PRESS || action == GLFW_REPEAT))
        {
            if (!shiftPressed)
            {
                lastObj.position[1] -= 0.5;
            }
            else
            {
                lastObj.position[2] -= 0.5;
            }
            positionChanged = true;
        }
        if (key == GLFW_KEY_RIGHT && (action == GLFW_PRESS || action == GLFW_REPEAT))
        {
            lastObj.position[0] += 0.5;
            positionChanged = true;
        }
        if (key == GLFW_KEY_LEFT && (action == GLFW_PRESS || action == GLFW_REPEAT))
        {
            lastObj.position[0] -= 0.5;
            positionChanged = true;
        }
        if (positionChanged)
        {
            UploadInitializingObjectState(objs.size() - 1);
        }
    }
}

void MouseCallback(GLFWwindow *window, double xPosition, double yPosition)
{
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) != GLFW_PRESS)
    {
        lastX = static_cast<float>(xPosition);
        lastY = static_cast<float>(yPosition);
        return;
    }
    // 0----> +x
    // |
    // |
    // +y
    float xOffset = xPosition - lastX;
    float yOffset = lastY - yPosition;
    lastX = xPosition;
    lastY = yPosition;
    // Adjust the sensitivity of the mouse movement for smoother camera rotation.
    float sensitivity = 0.1f;
    xOffset *= sensitivity;
    yOffset *= sensitivity;
    // Update the yaw and pitch angles based on mouse movement.
    yaw += xOffset;
    pitch += yOffset;
    // Constrain the pitch angle to prevent the camera from flipping upside down.
    if (pitch > 89.0f)
        pitch = 89.0f;
    if (pitch < -89.0f)
        pitch = -89.0f;

    glm::vec3 front;
    front.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
    front.y = sin(glm::radians(pitch));
    front.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
    cameraFront = glm::normalize(front);
}

void MouseButtonCallback(GLFWwindow *window, int button, int action, int mods)
{
    (void)mods;
    if (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS)
    {
        double xPosition = 0.0;
        double yPosition = 0.0;
        glfwGetCursorPos(window, &xPosition, &yPosition);
        lastX = static_cast<float>(xPosition);
        lastY = static_cast<float>(yPosition);
        return;
    }

    if (button == GLFW_MOUSE_BUTTON_LEFT)
    {
        if (action == GLFW_PRESS)
        {
            objs.emplace_back(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0f, 0.0f, 0.0f), initMass);
            objs.back().initializing = true;
        }
        if (action == GLFW_RELEASE && !objs.empty())
        {
            objs.back().initializing = false;
            objs.back().launched = true;
            SynchronizeObjectGpuProperties(objs.size() - 1);
        }
    }
}

void ScrollCallback(GLFWwindow *window, double xOffset, double yOffset)
{
    (void)window;
    (void)xOffset;
    float cameraSpeed = 50000.0f * deltaTime;
    if (yOffset > 0)
        cameraPos += cameraSpeed * cameraFront;
    else if (yOffset < 0)
        cameraPos -= cameraSpeed * cameraFront;
}

glm::vec3 SphericalToCartesian(float radius, float theta, float phi)
{
    float x = radius * sin(theta) * cos(phi);
    float y = radius * cos(theta);
    float z = radius * sin(theta) * sin(phi);
    return glm::vec3(x, y, z);
}

void DrawGrid(GLuint renderingShaderProgram, GLuint gridVAO, size_t indexCount,
              const ShaderUniformLocations &uniformLocations)
{
    glUseProgram(renderingShaderProgram);
    glUniform4f(uniformLocations.gridObjectColor, 1.0f, 1.0f, 1.0f, 0.25f);
    glm::mat4 model = glm::mat4(1.0f);
    glUniformMatrix4fv(uniformLocations.gridModel, 1, GL_FALSE, glm::value_ptr(model));
    glBindVertexArray(gridVAO);
    // glPointSize(5.0f);
    glDrawElements(GL_LINES, indexCount, GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);
}

void DrawObjects(GLuint objectRenderingShaderProgram, const std::vector<Object> &objects)
{
    // Check conditions before rendering to avoid OpenGL errors and ensure valid state.
    if (objects.empty())
    {
        return;
    }

    if (objectMesh.objectVAO == 0 || objectMesh.vertexCount <= 0)
    {
        throw std::runtime_error("Shared object rendering geometry is unavailable");
    }
    if (!gpuMemoryManager.Contains(BufferRole::CurrentState) ||
        !gpuMemoryManager.Contains(BufferRole::ObjectDerived) ||
        !gpuMemoryManager.Contains(BufferRole::ObjectRender))
    {
        throw std::runtime_error("Object rendering buffers are unavailable");
    }

    if (objects.size() > static_cast<size_t>(std::numeric_limits<GLsizei>::max()))
    {
        throw std::length_error("Object instance count exceeds OpenGL limits");
    }
    const size_t validStateCount = gpuMemoryManager.Get(BufferRole::CurrentState).LogicalCount();
    const size_t validDerivedCount = gpuMemoryManager.Get(BufferRole::ObjectDerived).LogicalCount();
    const size_t validRenderCount = gpuMemoryManager.Get(BufferRole::ObjectRender).LogicalCount();
    if (objects.size() > validStateCount || objects.size() > validDerivedCount ||
        objects.size() > validRenderCount)
    {
        throw std::out_of_range("Object instance count exceeds valid GPU records");
    }
    // Check GPU state indices match the order of objects in the vector to ensure correct rendering.
    for (size_t index = 0; index < objects.size(); ++index)
    {
        if (objects[index].gpuStateIndex != index)
        {
            throw std::logic_error("Object instance order does not match packed GPU state slots");
        }
    }

    glUseProgram(objectRenderingShaderProgram);
    gpuMemoryManager.Bind(BufferRole::CurrentState);
    gpuMemoryManager.Bind(BufferRole::ObjectDerived);
    gpuMemoryManager.Bind(BufferRole::ObjectRender);
    glBindVertexArray(objectMesh.objectVAO);
    glDrawArraysInstanced(GL_TRIANGLES, 0, objectMesh.vertexCount,
                          static_cast<GLsizei>(objects.size()));
    glBindVertexArray(0);
}

std::vector<float> CreateGridVertices(float size, int divisions)
{
    std::vector<float> vertices;
    int numNodesPerSide = divisions + 1;
    vertices.reserve(numNodesPerSide * numNodesPerSide * 3);

    float step = size / divisions;
    float halfSize = size / 2.0f;
    float baseY = -900.0f;

    for (int zStep = 0; zStep <= divisions; ++zStep)
    {
        float z = -halfSize + zStep * step;
        for (int xStep = 0; xStep <= divisions; ++xStep)
        {
            float x = -halfSize + xStep * step;
            vertices.push_back(x);
            vertices.push_back(baseY);
            vertices.push_back(z);
        }
    }
    return vertices;
}

std::vector<unsigned int> CreateGridIndices(int divisions)
{
    std::vector<unsigned int> indices;
    int rowSize = divisions + 1;
    size_t totalIndices = 4 * divisions * (divisions + 1);
    indices.reserve(totalIndices);

    for (int z = 0; z <= divisions; ++z)
    {
        for (int x = 0; x < divisions; ++x)
        {
            int current = z * rowSize + x;
            indices.push_back(current);
            indices.push_back(current + 1);
        }
    }

    for (int z = 0; z < divisions; ++z)
    {
        for (int x = 0; x <= divisions; ++x)
        {
            int current = z * rowSize + x;
            indices.push_back(current);
            indices.push_back(current + rowSize);
        }
    }

    return indices;
}

std::vector<Object> CreateRandomOrbiters(int count, const glm::dvec3 &center, double centralMass)
{
    (void)centralMass;
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> radiusDist(4000.0, 12000.0);
    std::uniform_real_distribution<double> angleDist(0.0, 2.0 * glm::pi<double>());
    std::uniform_real_distribution<double> massDist(1.0e20, 3.0e23);
    std::uniform_real_distribution<double> speedDist(120.0, 260.0);
    std::uniform_real_distribution<double> tiltDist(-0.15, 0.15);

    std::vector<Object> generated;
    generated.reserve(count);

    for (int i = 0; i < count; ++i)
    {
        double radius = radiusDist(rng);
        double angle = angleDist(rng);
        double tilt = tiltDist(rng);
        double orbitalSpeed = speedDist(rng);

        glm::dvec3 position(center.x + radius * std::cos(angle), center.y + radius * tilt,
                            center.z + radius * std::sin(angle));
        glm::dvec3 velocity(-std::sin(angle) * orbitalSpeed, 0.0f, std::cos(angle) * orbitalSpeed);

        double mass = massDist(rng);
        generated.emplace_back(position, velocity, mass, 3344.0f);
        generated.back().color =
            glm::vec4(0.2f + 0.8f * static_cast<float>((i * 7) % 5) / 4.0f,
                      0.2f + 0.8f * static_cast<float>((i * 11) % 5) / 4.0f,
                      0.2f + 0.8f * static_cast<float>((i * 13) % 5) / 4.0f, 1.0f);
    }

    return generated;
}

std::vector<Object> CreateObjects(const std::string &objectFilePath, int randomObjectCount)
{
    if (!objectFilePath.empty())
    {
        std::ifstream objectFile(objectFilePath);
        if (!objectFile)
        {
            throw std::runtime_error("Unable to open object file: " + objectFilePath);
        }

        std::vector<Object> loadedObjects;
        std::string line;
        size_t lineNumber = 0;
        while (std::getline(objectFile, line))
        {
            ++lineNumber;
            if (line.empty() || line.front() == '#')
            {
                continue;
            }

            std::stringstream values(line);
            char separator = 0;
            double positionX = 0.0;
            double positionY = 0.0;
            double positionZ = 0.0;
            double velocityX = 0.0;
            double velocityY = 0.0;
            double velocityZ = 0.0;
            double mass = 0.0;
            double density = 3344.0;
            float red = 0.0f;
            float green = 0.0f;
            float blue = 0.0f;

            if (!(values >> positionX >> separator && separator == ',' &&
                  values >> positionY >> separator && separator == ',' &&
                  values >> positionZ >> separator && separator == ',' &&
                  values >> velocityX >> separator && separator == ',' &&
                  values >> velocityY >> separator && separator == ',' &&
                  values >> velocityZ >> separator && separator == ',' &&
                  values >> mass >> separator && separator == ',' &&
                  values >> density >> separator && separator == ',' &&
                  values >> red >> separator && separator == ',' && values >> green >> separator &&
                  separator == ',' && values >> blue))
            {
                throw std::runtime_error("Invalid object data at line " +
                                         std::to_string(lineNumber) + " in " + objectFilePath);
            }

            loadedObjects.emplace_back(glm::dvec3(positionX, positionY, positionZ),
                                       glm::dvec3(velocityX, velocityY, velocityZ), mass, density);
            loadedObjects.back().color = glm::vec4(red, green, blue, 1.0f);
        }
        return loadedObjects;
    }

    std::vector<Object> defaultObjects = {
        Object(glm::dvec3(3844, 0, 0), glm::dvec3(0, 0, 228), 7.34767309e22, 3344),
        Object(glm::dvec3(0, 0, 0), glm::dvec3(0, 0, 0), 5.97219e24, 5515)};
    auto randomBodies =
        CreateRandomOrbiters(randomObjectCount, glm::dvec3(0.0, 0.0, 0.0), 5.97219e24f);
    defaultObjects.insert(defaultObjects.end(), randomBodies.begin(), randomBodies.end());
    return defaultObjects;
}

std::vector<Object> LoadObjectsFromInputFile(const std::string &objectFilePath)
{
    if (objectFilePath.empty())
    {
        throw std::invalid_argument("Object input file path must not be empty");
    }

    std::vector<Object> loadedObjects = CreateObjects(objectFilePath, 0);
    if (loadedObjects.empty())
    {
        throw std::runtime_error("Object input file contains no object rows: " + objectFilePath);
    }

    std::cout << "Loaded " << loadedObjects.size() << " objects from input file: " << objectFilePath
              << std::endl;
    return loadedObjects;
}