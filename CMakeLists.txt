cmake_minimum_required(VERSION 4.2)

project(gravity_sim VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(BUILD_TESTING "Build GravitySim tests" OFF)

find_package(OpenGL REQUIRED)
find_package(GLEW CONFIG QUIET)
if(NOT TARGET GLEW::GLEW)
    find_package(GLEW REQUIRED)
endif()
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

add_library(gravity_graphics INTERFACE)
target_link_libraries(gravity_graphics INTERFACE OpenGL::GL GLEW::GLEW glfw glm::glm)
if(MSVC)
    target_compile_options(gravity_graphics INTERFACE /utf-8)
    target_compile_definitions(gravity_graphics INTERFACE NOMINMAX)
endif()

# The Visual Studio generator selects the configuration at build time.
set(gravity_bin "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")

function(add_gravity_executable target source_root)
    add_executable(${target} ${ARGN} "${source_root}/include/runtime_directory.hpp")
    target_include_directories(${target} PRIVATE "${source_root}/include")
    target_link_libraries(${target} PRIVATE gravity_graphics)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${gravity_bin}/${target}"
        VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:${target}>"
    )
endfunction()

# A data-only edit must refresh the target's own runtime directory without relinking.
function(stage_gravity_files target directory)
    set(files)
    foreach(filename IN LISTS ARGN)
        list(APPEND files "${CMAKE_CURRENT_SOURCE_DIR}/${directory}/${filename}")
    endforeach()
    get_filename_component(leaf "${directory}" NAME)
    set(destination "${gravity_bin}/${target}/${leaf}")
    set_source_files_properties(${files} PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(${target} PRIVATE ${files})
    add_custom_target(${target}_${leaf}
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${destination}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${files} "${destination}"
        DEPENDS ${files}
        VERBATIM
    )
    add_dependencies(${target} ${target}_${leaf})
endfunction()

# The CPU reference embeds both graphics shaders in the executable.
add_gravity_executable(baseline src/baseline
    src/baseline/gravity_sim_3Dgrid.cpp
    src/baseline/include/Modes.hpp
    src/baseline/include/frame_performance.hpp
    src/baseline/include/trajectory_csv.hpp
)
stage_gravity_files(baseline src/baseline/input default_objects.csv)

# The a5f9f93 snapshot has its own state, direct N-body solver and memory layout.
add_gravity_executable(cpu_hotpath_gpu_memory src/cpu_hotpath_gpu_memory
    src/cpu_hotpath_gpu_memory/gravity_sim_3Dgrid.cpp
    src/cpu_hotpath_gpu_memory/gravity_sim_3Dgrid_function.cpp
    src/cpu_hotpath_gpu_memory/gpu_memory_manager.cpp
    src/cpu_hotpath_gpu_memory/include/gravity_sim_3Dgrid_function.hpp
    src/cpu_hotpath_gpu_memory/include/gpu_memory_manager.hpp
)
stage_gravity_files(cpu_hotpath_gpu_memory src/cpu_hotpath_gpu_memory/shaders
    grid.vert grid.frag grid.comp objects.vert objects.frag nbody.comp integrate.comp
)
stage_gravity_files(cpu_hotpath_gpu_memory src/cpu_hotpath_gpu_memory/input
    default_objects.csv
)

# Only the active simulation and its benchmark share the octree implementation.
add_library(gravity_active_core STATIC
    src/gravity_sim_3Dgrid_state.cpp
    src/gravity_sim_3Dgrid_function.cpp
    src/gpu_memory_manager.cpp
    src/include/gravity_sim_3Dgrid_function.hpp
    src/include/gpu_memory_manager.hpp
    src/include/gpu_octree_types.hpp
    src/include/frame_performance.hpp
    src/include/trajectory_csv.hpp
)
target_include_directories(gravity_active_core PRIVATE src/include)
target_link_libraries(gravity_active_core PRIVATE gravity_graphics)
set(octree_shaders bounding_box.comp build_octree.comp mass_aggregation.comp)

add_gravity_executable(mass_aggregation src
    src/gravity_sim_3Dgrid.cpp
    src/include/Modes.hpp
)
target_link_libraries(mass_aggregation PRIVATE gravity_active_core)
stage_gravity_files(mass_aggregation src/shaders
    grid.vert grid.frag grid.comp objects.vert objects.frag
    ${octree_shaders} barnes_hut.comp collision.comp integrate.comp
)
stage_gravity_files(mass_aggregation src/input default_objects.csv)

add_gravity_executable(mass_aggregation_benchmark src src/mass_aggregation_benchmark.cpp)
target_link_libraries(mass_aggregation_benchmark PRIVATE gravity_active_core)
stage_gravity_files(mass_aggregation_benchmark src/shaders ${octree_shaders})

if(CMAKE_GENERATOR MATCHES "^Visual Studio")
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT mass_aggregation)
endif()

if(BUILD_TESTING)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    function(add_gravity_test name source_root)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_include_directories(test_${name} PRIVATE "${source_root}/include")
        target_link_libraries(test_${name} PRIVATE gravity_graphics)
        add_test(NAME ${name} COMMAND test_${name} ${ARGN}
            WORKING_DIRECTORY "$<TARGET_FILE_DIR:test_${name}>")
    endfunction()

    add_gravity_test(baseline_precision src/baseline
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/baseline_precision.csv")
    add_gravity_test(frame_performance src)
    add_gravity_test(rms_radius_export src)
    add_test(NAME python_tests COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover
        -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p "test_*.py")
    add_test(NAME runtime_assets COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_runtime.py"
        --build-dir "${CMAKE_BINARY_DIR}" --config "$<CONFIG>")
    add_test(NAME mass_aggregation COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_mass_aggregation.py"
        "$<TARGET_FILE:mass_aggregation_benchmark>")
endif()
