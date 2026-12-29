# The web version: the C++ of ../src as WebAssembly, on WebGPU. Configure with Emscripten:
#   emcmake cmake -S web -B web/build -G Ninja && ninja -C web/build
cmake_minimum_required(VERSION 3.21)
project(instantgs_web LANGUAGES CXX)
if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "web/ is built with Emscripten: run emcmake cmake -S web -B web/build -G Ninja")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(INSTANTGS_VERSION "" CACHE STRING "Version to report; empty: from the git tag, at every build")
get_filename_component(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)

add_custom_target(version BYPRODUCTS ${CMAKE_BINARY_DIR}/version.cpp
  COMMAND ${CMAKE_COMMAND} -DVERSION=${INSTANTGS_VERSION} -DSOURCE=${ROOT} -DOUT=${CMAKE_BINARY_DIR}/version.cpp
          -P ${ROOT}/cmake/version.cmake VERBATIM)
set_source_files_properties(${CMAKE_BINARY_DIR}/version.cpp PROPERTIES GENERATED ON)

file(GLOB SOURCES CONFIGURE_DEPENDS ${ROOT}/src/data/*.cpp ${ROOT}/src/raster/*.cpp ${ROOT}/src/train/*.cpp
     ${ROOT}/src/eval/*.cpp)
add_library(igs STATIC ${SOURCES} ${ROOT}/src/core/primitives.cpp ${ROOT}/src/core/platform.cpp src/context.cpp
            ${CMAKE_BINARY_DIR}/version.cpp)
add_dependencies(igs version)
target_include_directories(igs PUBLIC ${ROOT}/src ${ROOT}/third_party src)
target_compile_options(igs PUBLIC -fwasm-exceptions PRIVATE -Wall)
target_link_options(igs PUBLIC -fwasm-exceptions -sJSPI -sMODULARIZE -sEXPORT_ES6 -sINVOKE_RUN=0
  -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=4MB
  -lworkerfs.js)
set(PROGRAM_OPTIONS -sENVIRONMENT=web,worker,node -lnodefs.js -sEXPORTED_RUNTIME_METHODS=callMain,ENV,FS,HEAPU8,NODEFS,WORKERFS)

# The command-line program, for tests and measurements.
file(GLOB CLI_SOURCES CONFIGURE_DEPENDS ${ROOT}/src/cli/*.cpp)
add_executable(instantgs ${CLI_SOURCES})
target_link_libraries(instantgs PRIVATE igs)
target_link_options(instantgs PRIVATE ${PROGRAM_OPTIONS})

# The module behind the page.
file(GLOB APP_SOURCES CONFIGURE_DEPENDS src/app*.cpp)
add_executable(app ${APP_SOURCES} ${ROOT}/src/cli/session.cpp ${ROOT}/src/cli/score.cpp)
target_link_libraries(app PRIVATE igs)
target_link_options(app PRIVATE --no-entry -sENVIRONMENT=web,worker
  -sJSPI_EXPORTS=appOpen,appScene,appTrain,appRender,appSave,appScore -sEXPORTED_RUNTIME_METHODS=ccall,FS,HEAPU8,WORKERFS)

# The licenses of what app.js and app.wasm contain besides this project, for the page. Texts from the toolchain in use.
set(SYSTEM_LIB ${EMSCRIPTEN_ROOT_PATH}/system/lib)
file(READ ${ROOT}/third_party/stb/stb_image.h STB)
string(FIND "${STB}" "This software is available under 2 licenses" at REVERSE)
if(at EQUAL -1)
  message(FATAL_ERROR "stb_image.h has no license text")
endif()
string(SUBSTRING "${STB}" ${at} -1 STB)
string(REGEX REPLACE "-+[\r\n]*\\*/[\r\n]*$" "" STB "${STB}")
set(NOTICES "The page contains parts of the following software. This project's own license is in LICENSE.txt.\n")
function(add_notice name text)
  set(NOTICES "${NOTICES}\n\n==== ${name} ====\n\n${text}" PARENT_SCOPE)
endfunction()
add_notice("stb_image, stb_image_write (image files)" "${STB}")
foreach(entry "Emscripten (runtime)|${EMSCRIPTEN_ROOT_PATH}/LICENSE" "musl (C library)|${SYSTEM_LIB}/libc/musl/COPYRIGHT"
        "libc++ (C++ library)|${SYSTEM_LIB}/libcxx/LICENSE.TXT" "libc++abi|${SYSTEM_LIB}/libcxxabi/LICENSE.TXT"
        "libunwind|${SYSTEM_LIB}/libunwind/LICENSE.TXT" "compiler-rt|${SYSTEM_LIB}/compiler-rt/LICENSE.TXT")
  string(REPLACE "|" ";" entry "${entry}")
  list(GET entry 0 name)
  list(GET entry 1 path)
  file(READ ${path} text)
  add_notice("${name}" "${text}")
endforeach()
add_notice("dlmalloc (memory allocation)" "Written by Doug Lea and released to the public domain (CC0 1.0).\n")
string(REPLACE "\r" "" NOTICES "${NOTICES}")
file(WRITE ${CMAKE_BINARY_DIR}/THIRD_PARTY_NOTICES.txt "${NOTICES}")

# The module of the photo decoding workers: no GPU, no files.
add_executable(decode src/decode.cpp ${ROOT}/src/data/image.cpp ${ROOT}/src/data/json.cpp ${ROOT}/src/core/platform.cpp)
target_include_directories(decode PRIVATE ${ROOT}/src ${ROOT}/third_party src)
target_compile_options(decode PRIVATE -fwasm-exceptions -msimd128 -Wall)
target_link_options(decode PRIVATE -fwasm-exceptions --no-entry -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker
  -sFILESYSTEM=0 -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sABORTING_MALLOC=0 -sEXPORTED_FUNCTIONS=_malloc,_free
  -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,HEAPU8)
add_dependencies(app decode)

file(GLOB TESTS CONFIGURE_DEPENDS ${ROOT}/tests/*.cpp)
foreach(t ${TESTS})
  get_filename_component(n ${t} NAME_WE)
  add_executable(${n} ${t})
  target_link_libraries(${n} PRIVATE igs)
  target_link_options(${n} PRIVATE ${PROGRAM_OPTIONS})
endforeach()
