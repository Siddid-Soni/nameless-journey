# Builds the Windows llama.cpp runtime for SALTMERE: llama.dll + ggml*.dll + saltmere_llama.dll.
#
# The engine loads these at runtime (LoadLibraryExW in game/engine_rs/src/ml/llama_rt.rs), so they
# only need a matching C ABI: MSVC-built DLLs work with either the msvc or the gnu (mingw) exe.
#
#   cmake -S packaging/windows -B build/llama-win -G "Visual Studio 17 2022" -A x64 -DSALTMERE_GPU=vulkan
#   cmake --build build/llama-win --config Release --target saltmere_llama
#   -> build/llama-win/bin/Release/*.dll
#
# SALTMERE_GPU: cpu | vulkan (any GPU vendor, needs the Vulkan SDK to build) | cuda (NVIDIA, needs CUDA Toolkit)
cmake_minimum_required(VERSION 3.21)
project(saltmere_llama_win LANGUAGES C CXX)

# Must match the llama.cpp release the bridge was written against (third_party/llama_cpp/llama-b13331).
set(SALTMERE_LLAMA_TAG "b13331" CACHE STRING "llama.cpp git tag")
set(SALTMERE_GPU "vulkan" CACHE STRING "cpu | vulkan | cuda")
set(SALTMERE_LLAMA_SOURCE "" CACHE PATH "Optional local llama.cpp checkout (skips the git fetch)")

get_filename_component(SALTMERE_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
# Backends become separately loadable DLLs (ggml-cpu-*.dll, ggml-vulkan.dll, ggml-cuda.dll); the bridge's
# sl_backend_init() calls ggml_backend_load_all_from_path(<dll dir>) and picks the best one per machine.
set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

if(SALTMERE_GPU STREQUAL "cuda")
  set(GGML_CUDA ON CACHE BOOL "" FORCE)
elseif(SALTMERE_GPU STREQUAL "vulkan")
  set(GGML_VULKAN ON CACHE BOOL "" FORCE)
elseif(NOT SALTMERE_GPU STREQUAL "cpu")
  message(FATAL_ERROR "SALTMERE_GPU must be cpu, vulkan or cuda (got '${SALTMERE_GPU}')")
endif()

include(FetchContent)
if(SALTMERE_LLAMA_SOURCE)
  FetchContent_Declare(llama SOURCE_DIR "${SALTMERE_LLAMA_SOURCE}")
else()
  FetchContent_Declare(llama
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG ${SALTMERE_LLAMA_TAG}
    GIT_SHALLOW TRUE)
endif()
FetchContent_MakeAvailable(llama)

add_library(saltmere_llama SHARED "${SALTMERE_REPO}/npc_bench/_llama_bridge.cpp")
target_compile_features(saltmere_llama PRIVATE cxx_std_17)
target_link_libraries(saltmere_llama PRIVATE llama ggml ggml-base)
set_target_properties(saltmere_llama PROPERTIES
  PREFIX ""                          # saltmere_llama.dll (Windows) / saltmere_llama.so (smoke builds)
  WINDOWS_EXPORT_ALL_SYMBOLS ON)     # export the extern "C" sl_* API without editing the bridge source
if(MSVC)
  target_compile_options(saltmere_llama PRIVATE /O2 /utf-8)
endif()
