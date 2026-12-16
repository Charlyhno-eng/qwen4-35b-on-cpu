cmake_minimum_required(VERSION 3.22)
project(qwen4-35b-on-cpu VERSION 0.1.0 LANGUAGES C CXX)

option(MINI_TERMINAL_UI "Build the interactive ncurses interface" ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Leave unused llama.cpp entry points out of the Release binaries.
add_compile_options(
    $<$<CONFIG:Release>:-ffunction-sections>
    $<$<CONFIG:Release>:-fdata-sections>)
add_link_options($<$<CONFIG:Release>:LINKER:--gc-sections>)

# Build only the local llama.cpp library and its built-in CPU backend.
set(BUILD_SHARED_LIBS OFF)
set(LLAMA_USE_SYSTEM_GGML OFF)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_APP OFF)
set(LLAMA_BUILD_MTMD OFF)
set(GGML_CPU ON)
set(GGML_BACKEND_DL OFF)
set(GGML_CPU_ALL_VARIANTS OFF)
set(GGML_CCACHE OFF)
set(GGML_CPU_KLEIDIAI OFF)
set(GGML_CPU_REPACK OFF)
set(GGML_OPENMP OFF)
set(GGML_OPENMP_FETCH OFF)

# Extract the pinned source archive from this checkout.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(llama_cpp
    URL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp-e0c4891-qwen4-cpu.tar.gz"
    URL_HASH SHA256=7e6e3b8ca1049645f67acf1bee188102773395c11d2347d6d8e37af8b951dac9
)
FetchContent_MakeAvailable(llama_cpp)
include(cmake/QwenMapping.cmake)
find_package(Threads REQUIRED)
add_library(mini-engine STATIC src/engine.c src/backend/qwen_chat_sampler.c src/backend/pack.cpp)
target_compile_definitions(mini-engine PRIVATE MINI_DRAFT_VOCAB=${mini_draft_vocab})
target_include_directories(mini-engine PRIVATE "${llama_cpp_SOURCE_DIR}/src")
target_include_directories(mini-engine PUBLIC src)
target_compile_features(mini-engine PUBLIC c_std_11 PRIVATE cxx_std_17)
target_compile_options(mini-engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mini-engine PRIVATE llama Threads::Threads)
find_package(OpenSSL QUIET COMPONENTS Crypto)
if(OpenSSL_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(mini-engine PRIVATE MINI_PACK_CACHE)
    target_link_libraries(mini-engine PRIVATE OpenSSL::Crypto)
endif()
set(mini_chat_target qwen4-35b-on-cpu)
if(MINI_TERMINAL_UI AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$"
        AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
    enable_language(ASM)
    add_executable(qwen4-35b-on-cpu src/app/welcome.c src/app/linux_start.S)
    target_compile_features(qwen4-35b-on-cpu PRIVATE c_std_11)
    target_compile_options(qwen4-35b-on-cpu PRIVATE
        "$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Wpedantic;-Os;-ffreestanding;-fPIE;-fno-stack-protector;-fno-unwind-tables;-fno-asynchronous-unwind-tables>")
    set(mini_welcome_layout "${CMAKE_CURRENT_SOURCE_DIR}/src/app/welcome.ld")
    target_link_options(qwen4-35b-on-cpu PRIVATE -nostdlib -static-pie
        "LINKER:--no-dynamic-linker,-T,${mini_welcome_layout}"
        $<$<CONFIG:Release>:LINKER:--strip-all>)
    set_property(TARGET qwen4-35b-on-cpu APPEND PROPERTY LINK_DEPENDS "${mini_welcome_layout}")
    set(mini_chat_target qwen4-35b-on-cpu-chat)
    add_dependencies(qwen4-35b-on-cpu qwen4-35b-on-cpu-chat)
endif()

add_executable(${mini_chat_target}
    src/app/main.c
    src/app/engine_loader.c
    src/app/model_preference.c
    src/app/terminal_io.c)
target_include_directories(${mini_chat_target} PRIVATE src)
target_compile_features(${mini_chat_target} PRIVATE c_std_11)
target_link_libraries(${mini_chat_target} PRIVATE ${CMAKE_DL_LIBS})
if(MINI_TERMINAL_UI)
    set(CURSES_NEED_WIDE TRUE)
    find_package(Curses REQUIRED)
    target_sources(${mini_chat_target} PRIVATE src/app/terminal_chat.c)
    target_compile_definitions(${mini_chat_target} PRIVATE MINI_TERMINAL_UI)
    target_include_directories(${mini_chat_target} PRIVATE ${CURSES_INCLUDE_DIRS})
    target_link_libraries(${mini_chat_target} PRIVATE ${CURSES_LIBRARIES} Threads::Threads)
endif()
target_compile_options(${mini_chat_target} PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-Os>)
target_link_options(${mini_chat_target} PRIVATE $<$<CONFIG:Release>:LINKER:--strip-all>)

add_library(qwen4-35b-on-cpu-engine MODULE src/app/engine_module.c)
target_link_libraries(qwen4-35b-on-cpu-engine PRIVATE mini-engine)
target_link_options(qwen4-35b-on-cpu-engine PRIVATE
    LINKER:--exclude-libs,ALL
    $<$<CONFIG:Release>:LINKER:--strip-all>)
set_target_properties(qwen4-35b-on-cpu-engine PROPERTIES PREFIX "")
add_dependencies(${mini_chat_target} qwen4-35b-on-cpu-engine)

add_executable(qwen4-35b-on-cpu-bench EXCLUDE_FROM_ALL
    src/app/benchmark.c
    src/app/terminal_io.c)
target_compile_options(qwen4-35b-on-cpu-bench PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(qwen4-35b-on-cpu-bench PRIVATE mini-engine)

add_executable(check-decode EXCLUDE_FROM_ALL tests/check_decode.c)
target_link_libraries(check-decode PRIVATE ggml)
if(MINI_VERIFY_FOUR)
    target_compile_definitions(check-decode PRIVATE MINI_VERIFY_FOUR)
    target_compile_definitions(mini-engine PRIVATE MINI_VERIFY_FOUR)
endif()

if(TARGET qwen4-35b-on-cpu-chat)
    include(CTest)
    if(BUILD_TESTING)
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME memory-startup COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_memory.py"
                --binary $<TARGET_FILE:qwen4-35b-on-cpu>)
            set_tests_properties(memory-startup PROPERTIES TIMEOUT 20)
        endif()
    endif()
endif()
