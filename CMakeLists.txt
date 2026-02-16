cmake_minimum_required(VERSION 3.18)
project(hdf5_mat73_reader VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

find_package(HDF5 REQUIRED COMPONENTS C)

add_library(hdf5_mat73
    src/mat73_reader.cpp
)

target_include_directories(hdf5_mat73
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${HDF5_INCLUDE_DIRS}
)

target_link_libraries(hdf5_mat73
    PUBLIC
        ${HDF5_LIBRARIES}
)

add_executable(hdf5_list_variables
    examples/list_variables.cpp
)

target_link_libraries(hdf5_list_variables PRIVATE hdf5_mat73)

add_executable(hdf5_dump_value
    examples/dump_value.cpp
)

target_link_libraries(hdf5_dump_value PRIVATE hdf5_mat73)

add_executable(hdf5_dump_json
    examples/dump_json.cpp
)

target_link_libraries(hdf5_dump_json PRIVATE hdf5_mat73)

if(BUILD_TESTING)
    add_executable(hdf5_tests
        tests/mat73_reader_tests.cpp
    )

    target_link_libraries(hdf5_tests PRIVATE hdf5_mat73)
    target_compile_definitions(hdf5_tests PRIVATE
        HDF5_TEST_MAT_FILE="${CMAKE_CURRENT_SOURCE_DIR}/examples/BLT1_001.mat"
    )

    add_test(NAME hdf5_mat73_reader_tests COMMAND hdf5_tests)
endif()
