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
target_link_options(igs PUBLIC -fwasm-exceptions -sJSPI -sMODULARIZE -sEXPORT_ES6 -sINVOKE_RUN=0 -sENVIRONMENT=web,worker,node
  -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=4MB
  -lnodefs.js -lworkerfs.js)
set(PROGRAM_OPTIONS -sEXPORTED_RUNTIME_METHODS=callMain,ENV,FS,HEAPU8,NODEFS,WORKERFS)

# The command-line program, for tests and measurements.
file(GLOB CLI_SOURCES CONFIGURE_DEPENDS ${ROOT}/src/cli/*.cpp)
add_executable(instantgs ${CLI_SOURCES})
target_link_libraries(instantgs PRIVATE igs)
target_link_options(instantgs PRIVATE ${PROGRAM_OPTIONS})

# The module behind the page.
file(GLOB APP_SOURCES CONFIGURE_DEPENDS src/app*.cpp)
add_executable(app ${APP_SOURCES} ${ROOT}/src/cli/session.cpp)
target_link_libraries(app PRIVATE igs)
target_link_options(app PRIVATE --no-entry
  -sJSPI_EXPORTS=appOpen,appScene,appTrain,appRender,appSave -sEXPORTED_RUNTIME_METHODS=ccall,FS,HEAPU8,WORKERFS)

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
