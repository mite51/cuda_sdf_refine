cmake_minimum_required(VERSION 3.20)
project(SDFRefine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include(FetchContent)

# GLFW
message(STATUS "Fetching GLFW...")
FetchContent_Declare(
  glfw
  GIT_REPOSITORY https://github.com/glfw/glfw.git
  GIT_TAG        3.3.8
  GIT_SHALLOW    TRUE
)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw)

# GLAD
message(STATUS "Fetching GLAD...")
FetchContent_Declare(
  glad
  GIT_REPOSITORY https://github.com/libigl/libigl-glad.git
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(glad)

# Dear ImGui
message(STATUS "Fetching Dear ImGui...")
FetchContent_Declare(
  imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG        v1.91.5
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(imgui)

find_package(OpenGL REQUIRED)
find_package(CUDAToolkit REQUIRED)

set(IMGUI_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

set(APP_SOURCES
    src/main.cpp
    src/Camera.cpp
    src/mesh/AdaptiveSDFEngine.cpp
    src/mesh/CoarseDualMesh.cu
    src/mesh/AdaptiveRefine.cu
    src/mesh/RenderExport.cu
    src/mesh/FlexiCubesBench.cu
)

add_executable(SDFRefine ${APP_SOURCES} ${IMGUI_SOURCES})
set_target_properties(SDFRefine PROPERTIES OUTPUT_NAME cuda_sdf_refine)

target_include_directories(SDFRefine PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

if(TARGET glad)
    target_link_libraries(SDFRefine PRIVATE glad)
else()
    target_include_directories(SDFRefine PRIVATE ${glad_SOURCE_DIR}/include)
    target_sources(SDFRefine PRIVATE ${glad_SOURCE_DIR}/src/glad.c)
endif()

target_link_libraries(SDFRefine PRIVATE
    glfw
    OpenGL::GL
    CUDA::cudart
)

set_target_properties(SDFRefine PROPERTIES
    CUDA_ARCHITECTURES "89"
    CUDA_SEPARABLE_COMPILATION OFF
)

if(MSVC)
    target_compile_options(SDFRefine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W3 /MP>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda -lineinfo>
    )
else()
    target_compile_options(SDFRefine PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda -lineinfo>
    )
endif()

# Copy assets next to build targets
file(COPY ${CMAKE_SOURCE_DIR}/assets/ DESTINATION ${CMAKE_BINARY_DIR}/assets)
file(COPY ${CMAKE_SOURCE_DIR}/assets/ DESTINATION ${CMAKE_BINARY_DIR}/Release/assets)
file(COPY ${CMAKE_SOURCE_DIR}/assets/ DESTINATION ${CMAKE_BINARY_DIR}/Debug/assets)
