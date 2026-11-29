#include "gravity_sim_3Dgrid_function.hpp"

// Simulation and compute configuration.
const double kGravitationalConstant = 6.6743e-11;
const glm::vec3 kInitialCameraPosition(0.0f, 1000.0f, 5000.0f);
const float kSpeedOfLight = 299792458.0; // đổi từ float qua double
float initMass = 5.0f * pow(10, 20) / 5; // đổi từ float qua double
int numRandomObjects = 200;
float gridSize = 30000.0f;
int gridDivisions = 200;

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
float deltaTime = 0.0f;
float lastFrame = 0.0f;

// OpenGL resources and simulation objects shared by the render loop and callbacks.
std::vector<Object> objs = {};
GLuint gridVAO = 0;
GLuint gridEBO = 0;
GpuMemoryManager gpuMemoryManager;
size_t gridNodeCount = 0;
size_t gridIndexCount = 0;
size_t objectStateCapacity = 0;

// Mass aggregation
float CEll_SIZE = gridSize / gridDivisions;
float worldMin = -gridSize / 2.0f;
float worldMax = gridSize / 2.0f;
GLuint objectCellID = 0;

// numerical error
double dt = 1.0 / 96.0;

