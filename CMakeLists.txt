cmake_minimum_required(VERSION 3.20)
project(CoordLabeler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Dependencies via FetchContent ─────────────────────────────────────────────
include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# SDL3
FetchContent_Declare(
    SDL3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG        release-3.2.4
    GIT_SHALLOW    TRUE
)
set(SDL_SHARED  OFF CACHE BOOL "" FORCE)
set(SDL_STATIC  ON  CACHE BOOL "" FORCE)
# Fix link errors on Ubuntu 22.04: SDL3 detects strlcpy/wcslcpy at configure
# time but they don't exist as linkable symbols in glibc 2.35
set(HAVE_STRLCPY OFF CACHE BOOL "" FORCE)
set(HAVE_STRLCAT OFF CACHE BOOL "" FORCE)
set(HAVE_WCSLCPY OFF CACHE BOOL "" FORCE)
set(HAVE_WCSLCAT OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(SDL3)

# Dear ImGui (with docking branch)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.91.9-docking
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(imgui)

# stb (single-header image loader)
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(stb)

# ── Executable ────────────────────────────────────────────────────────────────
add_executable(CoordLabeler
    main.cpp

    # ImGui core
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp

    # SDL3 backends
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdlrenderer3.cpp
)

target_include_directories(CoordLabeler PRIVATE
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
    ${stb_SOURCE_DIR}
)

target_link_libraries(CoordLabeler PRIVATE SDL3::SDL3-static)

# Platform-specific
if(WIN32)
    # No console window in Release builds on Windows
    set_target_properties(CoordLabeler PROPERTIES
        WIN32_EXECUTABLE $<CONFIG:Release>)
    target_link_libraries(CoordLabeler PRIVATE dwmapi)
endif()

if(UNIX AND NOT APPLE)
    # dlopen/dlsym for the X11 error handler (WSL2 robustness)
    target_link_libraries(CoordLabeler PRIVATE ${CMAKE_DL_LIBS})
endif()

if(MSVC)
    target_compile_options(CoordLabeler PRIVATE /W3 /wd4996)
    target_compile_definitions(CoordLabeler PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(CoordLabeler PRIVATE
        -Wall -Wextra -Wno-unused-parameter
        -Wno-missing-field-initializers)   # suppresses stb_image_write.h warnings
endif()

# Default to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "SDL3 source: ${sdl3_SOURCE_DIR}")
message(STATUS "ImGui source: ${imgui_SOURCE_DIR}")