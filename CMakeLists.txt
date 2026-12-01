cmake_minimum_required(VERSION 3.20)

project(sat_network_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SAT_SYNTH_ENABLE_SANITIZERS "Build project targets with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(SAT_SYNTH_ENABLE_WARNINGS "Build project targets with -Wall -Wextra -Wpedantic" ON)

include(CTest)
include(FetchContent)

# The release archive holds just the headers and the build script (2 MB); even a shallow clone of the repository
# is 190 MB.
FetchContent_Declare(
  nlohmann_json
  URL      https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_Declare(
  cxxopts
  GIT_REPOSITORY https://github.com/jarro2783/cxxopts.git
  GIT_TAG        v3.3.1
  GIT_SHALLOW    TRUE
  GIT_PROGRESS   TRUE
)

FetchContent_MakeAvailable(nlohmann_json cxxopts)

# Only the header-only dynamic_bitset is used, so fetch it and the seven libraries its headers include (13 MB)
# rather than all of Boost (800 MB unpacked in every build directory). A missing library shows up as a missing
# header when the version is raised. SOURCE_SUBDIR names a directory without a CMakeLists.txt, which keeps the
# libraries' own build scripts and tests out of this build.
set(SAT_SYNTH_BOOST_VERSION 1.92.0)
set(SAT_SYNTH_BOOST_LIBRARIES assert config container_hash core describe dynamic_bitset mp11 throw_exception)
add_library(sat_synth_boost INTERFACE)
foreach(library IN LISTS SAT_SYNTH_BOOST_LIBRARIES)
  FetchContent_Declare(
    boost_${library}
    GIT_REPOSITORY https://github.com/boostorg/${library}.git
    GIT_TAG        boost-${SAT_SYNTH_BOOST_VERSION}
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  include
  )
  FetchContent_MakeAvailable(boost_${library})
  target_include_directories(sat_synth_boost SYSTEM INTERFACE "${boost_${library}_SOURCE_DIR}/include")
endforeach()

# Treat the headers of a fetched dependency as system headers, so that its warnings stay out of our builds.
function(sat_synth_system_headers target)
  get_target_property(include_directories ${target} INTERFACE_INCLUDE_DIRECTORIES)
  if(include_directories)
    set_target_properties(${target} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${include_directories}")
  endif()
endfunction()
sat_synth_system_headers(nlohmann_json)
sat_synth_system_headers(cxxopts)

find_path(Z3_INCLUDE_DIR z3++.h REQUIRED)
find_library(Z3_LIBRARY z3 REQUIRED)

# Flags for the targets of this project (not for the fetched dependencies).
add_library(sat_synth_build_flags INTERFACE)
if(SAT_SYNTH_ENABLE_WARNINGS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(sat_synth_build_flags INTERFACE -Wall -Wextra -Wpedantic)
endif()
if(SAT_SYNTH_ENABLE_SANITIZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "SAT_SYNTH_ENABLE_SANITIZERS requires GCC or Clang")
  endif()
  target_compile_options(sat_synth_build_flags INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(sat_synth_build_flags INTERFACE -fsanitize=address,undefined)
endif()

add_library(sat_synth_core
  cpp/analysis.cpp
  cpp/assumptions.cpp
  cpp/cli.cpp
  cpp/config.cpp
  cpp/datasets.cpp
  cpp/encoding.cpp
  cpp/logging.cpp
  cpp/lut_expression.cpp
  cpp/mask.cpp
  cpp/postprocess.cpp
  cpp/postprocess_canonical.cpp
  cpp/postprocess_common.cpp
  cpp/postprocess_generators.cpp
  cpp/postprocess_resynthesis.cpp
  cpp/postprocess_score.cpp
  cpp/program.cpp
  cpp/solver.cpp
  cpp/symbolic_verifier.cpp
)
target_include_directories(sat_synth_core PUBLIC cpp)
target_include_directories(sat_synth_core SYSTEM PUBLIC ${Z3_INCLUDE_DIR})
target_link_libraries(sat_synth_core
  PUBLIC ${Z3_LIBRARY} sat_synth_boost cxxopts::cxxopts nlohmann_json::nlohmann_json
  PRIVATE sat_synth_build_flags
)

add_executable(sat_synth_cpp cpp/sat_synth_cpp.cpp)
target_link_libraries(sat_synth_cpp PRIVATE sat_synth_core sat_synth_build_flags)

add_executable(sat_synth_codegen cpp/sat_synth_codegen.cpp)
target_link_libraries(sat_synth_codegen PRIVATE sat_synth_core sat_synth_build_flags)

if(BUILD_TESTING)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.16.1
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
  )
  FetchContent_MakeAvailable(Catch2)

  add_executable(cpp_unit_tests
    cpp/tests/analysis_tests.cpp
    cpp/tests/assumptions_tests.cpp
    cpp/tests/cli_tests.cpp
    cpp/tests/config_tests.cpp
    cpp/tests/datasets_tests.cpp
    cpp/tests/integration_tests.cpp
    cpp/tests/lut_tests.cpp
    cpp/tests/mask_tests.cpp
    cpp/tests/postprocess_tests.cpp
    cpp/tests/program_tests.cpp
    cpp/tests/solver_tests.cpp
    cpp/tests/symbolic_verifier_tests.cpp
  )
  target_link_libraries(cpp_unit_tests PRIVATE sat_synth_core sat_synth_build_flags Catch2::Catch2WithMain)
  add_test(NAME cpp_unit_tests COMMAND cpp_unit_tests)
endif()
