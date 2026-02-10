cmake_minimum_required(VERSION 3.23)

set( CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} )

add_library(nanortlib SHARED)

target_sources(nanortlib
  PRIVATE
    nanortlib.cpp
)

find_package(OpenMP)
target_link_libraries(nanortlib PRIVATE OpenMP::OpenMP_CXX)

