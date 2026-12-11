cmake_minimum_required(VERSION 3.23)

project(
  HPXFFT
  VERSION 0.2.0
  DESCRIPTION "Distributed 2D and 3D FFTs using HPX"
  HOMEPAGE_URL "https://github.com/constracktor/HPX-FFT"
  LANGUAGES CXX)

option(HPXFFT_ENABLE_FORMAT_TARGETS
       "Enable clang-format / cmake-format targets" ${PROJECT_IS_TOP_LEVEL})

option(HPXFFT_BUILD_CORE "Build the core library" ON)

option(HPXFFT_WITH_CUDA
       "Build the cuFFT (GPU) backend; needs HPX built with CUDA and Thrust"
       OFF)

if(HPXFFT_ENABLE_FORMAT_TARGETS)
  find_package(format QUIET)
  if(NOT format_FOUND)
    include(FetchContent)
    FetchContent_Declare(
      format
      GIT_REPOSITORY https://github.com/TheLartians/Format.cmake.git
      GIT_TAG v1.8.1
      QUIET)
    FetchContent_MakeAvailable(format)
  endif()
endif()
if(HPXFFT_BUILD_CORE)
  # Default architecture of the kernels (A100) unless given by the user
  # (-DCMAKE_CUDA_ARCHITECTURES or the CUDAARCHS environment variable). Set
  # before find_package(HPX): the config of an HPX built with CUDA enables the
  # CUDA language, which would fix the default of the compiler (e.g. sm_52)
  # otherwise.
  if(HPXFFT_WITH_CUDA
     AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES
     AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES
        80
        CACHE STRING "CUDA architectures of the kernels")
  endif()
  find_package(HPX 2.0 REQUIRED)
  if(HPXFFT_WITH_CUDA)
    if(NOT HPX_WITH_CUDA)
      message(
        FATAL_ERROR "HPXFFT_WITH_CUDA needs an HPX built with HPX_WITH_CUDA")
    endif()
    if(NOT HPX_WITH_THRUST)
      message(
        FATAL_ERROR "HPXFFT_WITH_CUDA needs an HPX built with HPX_WITH_THRUST "
                    "(device_vector serialization for the GPU exchange)")
    endif()
    if(NOT HPX_WITH_PARCELPORT_CUDA_SUPPORT)
      message(
        WARNING
          "HPX was built without CUDA-aware parcelport support: device data "
          "is staged through pinned host buffers by HPX")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit 12.8 REQUIRED)
  endif()
  find_package(PkgConfig REQUIRED)
  pkg_search_module(FFTW REQUIRED fftw3 IMPORTED_TARGET)
  if(NOT CMAKE_SKIP_INSTALL_RULES)
    # Our installs follow the standard GNU directory layout. This include needs
    # to come first since we need the CMAKE_INSTALL_* in the CMakeLists.txt of
    # each target.
    include(GNUInstallDirs)
  endif()

  add_subdirectory(core)

  if(NOT CMAKE_SKIP_INSTALL_RULES)
    include(CMakePackageConfigHelpers)
    # find_package(<package>) call for consumers to find this project
    set(package HPXFFT)

    # While the major version is 0, every minor release may break the API: a
    # request for 0.x only accepts 0.x.y (SameMajorVersion would accept 0.2.0
    # for 0.1). Switch to SameMajorVersion with 1.0.
    write_basic_package_version_file("${package}ConfigVersion.cmake"
                                     COMPATIBILITY SameMinorVersion)
    # Allow package maintainers to freely override the path for the configs
    set(HPXFFT_INSTALL_CMAKEDIR
        "${CMAKE_INSTALL_LIBDIR}/cmake/${package}"
        CACHE STRING
              "CMake package config location relative to the install prefix")
    set_property(CACHE HPXFFT_INSTALL_CMAKEDIR PROPERTY TYPE PATH)
    mark_as_advanced(HPXFFT_INSTALL_CMAKEDIR)

    configure_file(cmake/install-config.cmake.in
                   "${PROJECT_BINARY_DIR}/${package}Config.cmake" @ONLY)
    install(
      FILES "${PROJECT_BINARY_DIR}/${package}Config.cmake"
      DESTINATION "${HPXFFT_INSTALL_CMAKEDIR}"
      COMPONENT Development)

    install(
      FILES "${PROJECT_BINARY_DIR}/${package}ConfigVersion.cmake"
      DESTINATION "${HPXFFT_INSTALL_CMAKEDIR}"
      COMPONENT Development)

    install(
      EXPORT HPXFFTTargets
      NAMESPACE HPXFFT::
      DESTINATION "${HPXFFT_INSTALL_CMAKEDIR}"
      COMPONENT Development)

    if(PROJECT_IS_TOP_LEVEL)
      include(CPack)
    endif()
  endif()
endif()
