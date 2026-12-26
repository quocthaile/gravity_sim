#define main baseline_application_main
#include "../src/baseline/gravity_sim_3Dgrid.cpp"
#undef main

int main()
{
    if (!glfwInit())
    {
        std::cerr << "Failed to initialize GLFW for baseline precision test\n";
        return 1;
    }
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow *window = glfwCreateWindow(64, 64, "baseline precision test", nullptr, nullptr);
    if (!window)
    {
        std::cerr << "Failed to create a test window\n";
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK)
    {
        std::cerr << "Failed to initialize GLEW for baseline precision test\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    auto objects = CreateObjects("src/input/default_objects.csv", 0);
    bool passed = objects.size() >= 3;
    if (passed)
    {
        passed = objects[2].position.x == 3772.2772077985433 &&
                 objects[2].velocity.x == -70.35120493062793 &&
                 objects[2].mass == 2.703695434977132e23 &&
                 objects[2].density == 5752.837987862612;
    }

    Object first(glm::dvec3(100000000.125, 0.0, 0.0), glm::dvec3(0.5, 0.0, 0.0),
                 7.34767309e22, 3344.0);
    const double expectedRadius =
        std::pow((3.0 * first.mass / first.density) / (4.0 * 3.14159265359), 1.0 / 3.0) /
        100000.0;
    passed = passed && first.position.x == 100000000.125 &&
             std::abs(first.radius - expectedRadius) < 1e-14;
    first.UpdatePos(0.25);
    passed = passed && first.position.x == 100000000.25;

    Object second(glm::dvec3(100000002.25000001, 0.0, 0.0), glm::dvec3(0.0),
                  7.34767309e22, 3344.0);
    first.radius = 1.0;
    second.radius = 1.0;
    passed = passed && first.CheckCollision(second) == 1.0;
    second.position.x = 100000002.24999999;
    passed = passed && first.CheckCollision(second) == -0.2;

    for (auto &object : objects)
    {
        glDeleteVertexArrays(1, &object.VAO);
        glDeleteBuffers(1, &object.VBO);
    }
    glDeleteVertexArrays(1, &first.VAO);
    glDeleteBuffers(1, &first.VBO);
    glDeleteVertexArrays(1, &second.VAO);
    glDeleteBuffers(1, &second.VBO);
    glfwDestroyWindow(window);
    glfwTerminate();
    if (!passed)
    {
        std::cerr << "Baseline precision test failed\n";
        return 1;
    }
    std::cout << "Baseline precision test passed\n";
    return 0;
}
