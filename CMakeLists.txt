cmake_minimum_required(VERSION 4.2)

project(gravity_sim VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenGL REQUIRED)
find_package(GLEW CONFIG QUIET)
if(NOT TARGET GLEW::GLEW)
    find_package(GLEW REQUIRED)
endif()
find_package(glfw3 CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

# The Visual Studio generator selects the configuration at build time.
set(gravity_bin "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")

function(add_gravity_executable target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(${target} PRIVATE OpenGL::GL GLEW::GLEW glfw glm::glm)

    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8)
        # GravitySim uses std::max and std::numeric_limits<T>::max() after GL headers.
        target_compile_definitions(${target} PRIVATE NOMINMAX)
    endif()

    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${gravity_bin}/${target}"
        VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:${target}>"
    )
endfunction()

# Preserve the relative paths used by the C++ loaders. Refresh data on every
# target build, including shader-only edits that do not cause a C++ relink.
function(stage_gravity_files target directory)
    set(files)
    string(REPLACE "/" "_" stage_directory "${directory}")
    foreach(filename IN LISTS ARGN)
        list(APPEND files "${CMAKE_CURRENT_SOURCE_DIR}/${directory}/${filename}")
    endforeach()
    set(destination "${gravity_bin}/${target}/${directory}")
    set_source_files_properties(${files} PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(${target} PRIVATE ${files})
    add_custom_target(${target}_${stage_directory}
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${destination}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${files} "${destination}"
        DEPENDS ${files}
        VERBATIM
    )
    add_dependencies(${target} ${target}_${stage_directory})
endfunction()

set(gravity_gpu_sources
    src/gravity_sim_3Dgrid_state.cpp
    src/gravity_sim_3Dgrid_function.cpp
    src/gpu_memory_manager.cpp
)
set(octree_shaders bounding_box.comp build_octree.comp mass_aggregation.comp)
set(grid_shaders grid.vert grid.frag grid.comp)

# Active GPU simulation.
add_gravity_executable(gravity_sim_3Dgrid
    src/gravity_sim_3Dgrid.cpp
    ${gravity_gpu_sources}
)
stage_gravity_files(gravity_sim_3Dgrid shaders
    ${grid_shaders}
    ${octree_shaders}
    barnes_hut.comp collision.comp integrate.comp
    objects.vert objects.frag
)
stage_gravity_files(gravity_sim_3Dgrid input default_objects.csv)

# Direct N-body GPU simulation.
add_gravity_executable(gravity_sim_3Dgrid_gpu
    optimized_gpu/src/gravity_sim_3Dgrid_gpu.cpp
    optimized_gpu/src/gravity_sim_3Dgrid_gpu_function.cpp
    src/gpu_memory_manager.cpp
)

stage_gravity_files(gravity_sim_3Dgrid_gpu optimized_gpu/shaders_gpu
    grid_gpu.vert
    grid_gpu.frag
    grid_gpu.comp
    objects_gpu.vert
    objects_gpu.frag
    nbody_gpu.comp
    integrate_gpu.comp
)

stage_gravity_files(gravity_sim_3Dgrid_gpu input default_objects.csv)

# Direct CPU reference uses a separate main() and the same initial conditions.
add_gravity_executable(gravity_sim_3Dgrid_baseline
    src/gravity_sim_3Dgrid_baseline.cpp
)
stage_gravity_files(gravity_sim_3Dgrid_baseline shaders ${grid_shaders})
stage_gravity_files(gravity_sim_3Dgrid_baseline input default_objects.csv)

# The standalone aggregation benchmark creates its own objects.
add_gravity_executable(mass_aggregation_benchmark
    src/mass_aggregation_benchmark.cpp
    ${gravity_gpu_sources}
)
stage_gravity_files(mass_aggregation_benchmark shaders ${octree_shaders})

if(CMAKE_GENERATOR MATCHES "^Visual Studio")
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT gravity_sim_3Dgrid)
endif()
