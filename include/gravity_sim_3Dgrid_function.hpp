#pragma once

#include "gpu_memory_manager.hpp"
#include "gpu_octree_types.hpp"
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

extern const double kGravitationalConstant;
extern const double kSpeedOfLight; 


extern double dt;

class Object;
class TrajectoryCsv;
class FramePerformance;


// Stable logical object identity used for validation/result matching. It is independent of the
// object's vector index or GPU slot. 0 is reserved as "unassigned"; allocated IDs start at 1.
constexpr std::uint32_t kInvalidObjectId = 0;
std::uint32_t AllocateObjectId();

struct ShaderPrograms
{
    GLuint gridRendering = 0;
    GLuint gridCompute = 0;
    GLuint objectRendering = 0;
    GLuint boundingBoxCompute = 0;
    GLuint octreeBuildCompute = 0;
    GLuint massAggregationCompute = 0;
    GLuint barnesHutCompute = 0;
    GLuint collisionCompute = 0;
    GLuint nbodyCompute = 0;
    GLuint integrateCompute = 0;
};

struct ShaderUniformLocations
{
    GLint gridModel = -1;
    GLint gridObjectColor = -1;
    GLint gridView = -1;
    GLint gridProjection = -1;
    GLint objectView = -1;
    GLint objectProjection = -1;
};

struct ComputeUniformLocations
{
    GLint boundingBoxObjectCount = -1;
    GLint boundingBoxObjectCapacity = -1;
    GLint octreeBuildObjectCount = -1;
    GLint octreeBuildObjectCapacity = -1;

    GLint barnesHutObjectCount = -1;
    GLint barnesHutGravitationalConstant = -1;
    GLint barnesHutEpsilon = -1;
    GLint barnesHutTheta = -1;
    GLint barnesHutDt = -1;

    GLint collisionObjectCount = -1;

    GLint nbodyObjectCount = -1;
    GLint nbodyGravitationalConstant = -1;
    GLint nbodyEpsilon = -1;
    GLint nbodyDt = -1;

    GLint integrateObjectCount = -1;
    GLint integratePaused = -1;
    GLint integrateDt = -1;
    GLint integrateG = -1;
    GLint integrateEpsilon = -1;

    GLint gridObjectCount = -1;
    GLint gridWidth = -1;
    GLint gridHeight = -1;
};

GLFWwindow *StartGLU(bool hidden = false);
std::string LoadShaderSource(const std::string &filePath);
void CreateShaderProgram(ShaderPrograms &programs);
void InitializeComputeUniformLocations(const ShaderPrograms &programs,
                                       ComputeUniformLocations &locations);
// inline const glm::vec3 kInitialCameraPosition(0.0f, 1000.0f, 5000.0f);
glm::mat4 CreateScenePerspectiveProjection();
void InitializeGridRenderingUniforms(GLuint gridProgram, ShaderUniformLocations &uniformLocations);
void InitializeObjectRenderingUniforms(GLuint objectProgram,
                                       ShaderUniformLocations &uniformLocations);
void CreateUnitSphere();
void DestroyObjectRenderingResources();
GLuint CreateGraphicsProgram(const std::string &vertexFilePath,
                             const std::string &fragmentFilePath);
GLuint CreateComputeProgram(const std::string &filePath);
void CreateMeshBuffers(GLuint &VAO, GLuint &vbo, const float *vertices, size_t vertexCount,
                       GLuint *ebo = nullptr, const unsigned int *indices = nullptr,
                       size_t indexCount = 0);
std::vector<glm::vec4> CreateBaseGridGPU();
void InitializeGridRenderingResources(const std::vector<glm::vec4> &gridVertices,
                                      const std::vector<unsigned int> &gridIndices);
void ComputePipeline(const std::vector<glm::vec4> &basePositions);
void RunOctreeConstruction(GLuint boundingBoxShaderProgram, GLuint octreeBuildShaderProgram,
                           const ComputeUniformLocations &locations, size_t objectCount);
void RunMassAggregation(GLuint computeShaderProgram, size_t objectCount,
                        bool validateDebug = true);

struct MassAggregationNodeResult
{
    std::size_t nodeIndex = 0;
    std::size_t parentIndex = std::numeric_limits<std::size_t>::max();
    bool leaf = false;
    std::size_t childCount = 0;
    std::vector<std::size_t> childIndices;
    std::size_t objectCount = 0;
    double massGpu = 0.0;
    double massReference = 0.0;
    double massAbsoluteError = 0.0;
    glm::dvec3 comGpu{0.0};
    glm::dvec3 comReference{0.0};
    double comAbsoluteError = 0.0;
};

struct MassAggregationValidation
{
    std::vector<MassAggregationNodeResult> nodes;
    std::size_t activeObjectCount = 0;
    std::size_t leafCount = 0;
    double rootMassError = 0.0;
    double rootComError = 0.0;
};

MassAggregationValidation ValidateMassAggregation(std::size_t objectCount);
void RunBarnesHutCompute(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                         size_t objectCount, double epsilon, double theta, double timeStep);
void RunCollisionCompute(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                         size_t objectCount);
void RunNBodyCompute(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                     size_t objectCount, double epsilon, double timeStep);
void RunIntegration(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                    size_t objectCount, bool paused, double timeStep, double epsilon);
void RunObjectStateSync(GLFWwindow *window, size_t &objectCount);
void RunGpuStateTransition(GLuint nbodyShaderProgram, GLuint integrateShaderProgram,
                           const ComputeUniformLocations &locations, size_t objectCount,
                           double epsilon, bool paused, double timeStep,
                           TrajectoryCsv *trajectory = nullptr, std::size_t simulationStep = 0,
                           FramePerformance *timer = nullptr);
void RunBarnesHutStateTransition(GLuint barnesHutShaderProgram, GLuint collisionShaderProgram,
                                GLuint integrateShaderProgram,
                                const ComputeUniformLocations &locations, size_t objectCount,
                                double epsilon, double theta, bool paused, double timeStep,
                                TrajectoryCsv *trajectory, std::size_t simulationStep, FramePerformance *timer = nullptr);
void RunGridCompute(GLuint computeShaderProgram, const ComputeUniformLocations &locations,
                    size_t objectCount);
void Cleanup(const ShaderPrograms &shaderPrograms);
void BeginFrame();
void UpdateInitializingObject(GLFWwindow *window);
void UpdateCamera(const ShaderPrograms &shaderPrograms,
                  const ShaderUniformLocations &uniformLocations, glm::vec3 cameraPosition);
void KeyCallback(GLFWwindow *window, int key, int scanCode, int action, int mods);
void MouseCallback(GLFWwindow *window, double xPosition, double yPosition);
void MouseButtonCallback(GLFWwindow *window, int button, int action, int mods);
void ScrollCallback(GLFWwindow *window, double xOffset, double yOffset);
void InitializeGlfwCallbacks(GLFWwindow *window);
glm::vec3 SphericalToCartesian(float radius, float theta, float phi);
void DrawGrid(GLuint renderingShaderProgram, GLuint gridVAO, size_t indexCount,
              const ShaderUniformLocations &uniformLocations);
void DrawObjects(GLuint objectRenderingShaderProgram, const std::vector<Object> &objects);
std::vector<float> CreateGridVertices(float size, int divisions);
std::vector<unsigned int> CreateGridIndices(int divisions);
std::vector<Object> CreateRandomOrbiters(int count, const glm::dvec3 &center, double centralMass);
std::vector<Object> CreateObjects(const std::string &objectFilePath = {},
                                  int randomObjectCount = 0);
std::vector<Object> LoadObjectsFromInputFile(const std::string &objectFilePath);
class Object
{
  public:
    // Identity (stable logical ID, not the vector index / GPU slot)
    std::uint32_t id = kInvalidObjectId;
    // Set when this object is materialized in the GPU state buffers.
    size_t gpuStateIndex = std::numeric_limits<size_t>::max();
    // Rendering metadata
    glm::vec4 color = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    // Simulation state
    glm::dvec3 position = glm::dvec3(400, 300, 0);
    glm::dvec3 velocity = glm::dvec3(0, 0, 0);
    // Interaction state
    bool initializing = false;
    bool launched = false;
    bool target = false;
    // Physical parameter
    double mass;
    double density;
    // Derived state
    double radius; // đổi từ float qua double
    double rs;
    // Auxiliary state
    glm::dvec3 lastPos = position;
    // Constructor
    Object(glm::dvec3 initPosition, glm::dvec3 initVelocity, double mass, double density = 3344)
    {
        this->id = AllocateObjectId();
        this->position = initPosition;
        this->velocity = initVelocity;
        this->mass = mass;
        this->density = density;
        this->radius =
            pow(((3 * this->mass / this->density) / (4 * 3.14159265359)), (1.0 / 3.0)) / 100000;
        this->rs = (2 * kGravitationalConstant * this->mass) / (kSpeedOfLight * kSpeedOfLight);
    }
    void UpdatePosition(double dt)
    {
        // this->position[0] += this->velocity[0] / 94;
        // this->position[1] += this->velocity[1] / 94;
        // this->position[2] += this->velocity[2] / 94;
        this->position[0] += this->velocity[0] * dt;
        this->position[1] += this->velocity[1] * dt;
        this->position[2] += this->velocity[2] * dt;
        this->radius =
            pow(((3 * this->mass / this->density) / (4 * 3.14159265359)), (1.0 / 3.0)) / 100000;
    }
    glm::dvec3 GetPosition() const { return this->position; }

    void Accelerate(double x, double y, double z, double dt)
    {
        // this->velocity[0] += x / 96;
        // this->velocity[1] += y / 96;
        // this->velocity[2] += z / 96;
        this->velocity[0] += x * dt;
        this->velocity[1] += y * dt;
        this->velocity[2] += z * dt;
    }

    float CheckCollision(const Object &other)
    {
        double dx = other.position[0] - this->position[0];
        double dy = other.position[1] - this->position[1];
        double dz = other.position[2] - this->position[2];
        double distance = std::pow(dx * dx + dy * dy + dz * dz, (1.0f / 2.0f));
        if (other.radius + this->radius > distance)
        {
            return 0.0;
        }
        return 1.0f;
    }
};

struct GpuObjectState
{
    glm::dvec4 position;
    glm::dvec4 velocity;
};

struct GpuObjectPhysical
{
    glm::dvec4 massDensity;
};

struct GpuObjectDerived
{
    glm::dvec4 radiusRs;
};

struct GpuObjectControl
{
    std::uint32_t initializing;
    std::uint32_t launched;
    std::uint32_t target;
    // Stable logical object ID (mirrors Object::id). Reuses the former padding slot so the
    // struct stays 16 bytes and the std430 layout at binding 3 is unchanged.
    std::uint32_t id;
};

struct GpuObjectAcceleration
{
    glm::dvec4 acceleration;
};

struct GpuObjectCollision
{
    std::uint32_t overlapCount;
};

struct GpuObjectRender
{
    glm::vec4 color;
};

static_assert(sizeof(GpuObjectState) == 2 * sizeof(glm::dvec4));
static_assert(sizeof(GpuObjectPhysical) == sizeof(glm::dvec4));
static_assert(sizeof(GpuObjectDerived) == sizeof(glm::dvec4));
static_assert(sizeof(GpuObjectControl) == sizeof(glm::vec4));
static_assert(offsetof(GpuObjectControl, id) == 3 * sizeof(std::uint32_t));
static_assert(sizeof(GpuObjectAcceleration) == 32);
static_assert(sizeof(GpuObjectCollision) == 4);
static_assert(sizeof(GpuObjectRender) == sizeof(glm::vec4));

size_t CalculateObjectStateBufferCapacity(size_t requiredCount);
void ManageObjectStateBufferCapacity(size_t objectCount);
void objectGpuState(size_t firstObject, size_t objectCount);
void SynchronizeObjectStateBuffers(size_t &objectCount, size_t newObjectCount);
void SynchronizeObjectGpuProperties(size_t objectIndex);
void UploadInitializingObjectState(size_t objectIndex);

extern bool running;
extern bool pause;
extern glm::vec3 cameraPos;
extern glm::vec3 cameraFront;
extern glm::vec3 cameraUp;
extern float lastX;
extern float lastY;
extern float yaw;
extern float pitch;
extern double deltaTime;
extern double lastFrame;
extern double initMass;
extern int numRandomObjects;
extern float gridSize;
extern int gridDivisions;
extern const GLuint kGridLocalSizeX;
extern const GLuint kGridLocalSizeY;
extern std::vector<Object> objs;
extern GLuint gridVAO;
extern GLuint gridEBO;
extern GpuMemoryManager gpuMemoryManager;
extern size_t gridNodeCount;
extern size_t gridIndexCount;
extern size_t objectStateCapacity;
