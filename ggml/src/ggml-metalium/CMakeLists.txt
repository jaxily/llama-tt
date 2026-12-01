if("$ENV{TT_METAL_HOME}" STREQUAL "")
    message(FATAL_ERROR "TT_METAL_HOME is not set")
endif()

# Prefer an explicit override, then tens's build_Release tree, then the historical build/.
if(DEFINED ENV{TT_METAL_BUILD_DIR} AND NOT "$ENV{TT_METAL_BUILD_DIR}" STREQUAL "")
    set(TT_METAL_BUILD "$ENV{TT_METAL_BUILD_DIR}")
elseif(EXISTS "$ENV{TT_METAL_HOME}/build_Release")
    set(TT_METAL_BUILD "$ENV{TT_METAL_HOME}/build_Release")
elseif(EXISTS "$ENV{TT_METAL_HOME}/build")
    set(TT_METAL_BUILD "$ENV{TT_METAL_HOME}/build")
else()
    message(FATAL_ERROR
        "Could not find a tt-metal build directory under $ENV{TT_METAL_HOME} "
        "(tried build_Release and build). Set TT_METAL_BUILD_DIR to the build tree.")
endif()
message(STATUS "Metalium found. tt-metal build dir: ${TT_METAL_BUILD}")

# tt-metal 0.83 places _ttnncpp.so under lib/ (and also under ttnn/ on some trees).
set(TTNNCPP_SO "")
foreach(_cand
    "${TT_METAL_BUILD}/lib/_ttnncpp.so"
    "${TT_METAL_BUILD}/ttnn/_ttnncpp.so")
    if(EXISTS "${_cand}")
        set(TTNNCPP_SO "${_cand}")
        break()
    endif()
endforeach()
if(TTNNCPP_SO STREQUAL "")
    message(FATAL_ERROR "Could not find _ttnncpp.so under ${TT_METAL_BUILD} (tried lib/ and ttnn/)")
endif()
message(STATUS "ttnn C++ library: ${TTNNCPP_SO}")

ggml_add_backend_library(ggml-metalium
    ggml-metalium.cpp
    compiler.cpp
    utils.cpp
    rope.cpp
    soft_max.cpp
    wkv7.cpp
    slice_write_folded.cpp
    embedding.cpp
)

target_include_directories(ggml-metalium PRIVATE
    # Installed / build-tree headers (tt-logger, tt-umd, tt-metalium, hostdevcommon)
    ${TT_METAL_BUILD}/include
    # 0.83 installs the <reflect> header under metalium-thirdparty/ (not include root)
    ${TT_METAL_BUILD}/include/metalium-thirdparty
    # Metalium source
    $ENV{TT_METAL_HOME}
    $ENV{TT_METAL_HOME}/tt_metal
    $ENV{TT_METAL_HOME}/tt_metal/api
    $ENV{TT_METAL_HOME}/tt_stl
    # tt-umd 0.83 lives at tt-umd/api (headers like tt-umd/types/arch.hpp)
    $ENV{TT_METAL_HOME}/tt_metal/third_party/umd
    $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/tt-umd/api
    # Historical umd paths kept as fallbacks if an older tree is used
    $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device
    $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device/api
    $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device/api/umd
    $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device/api/umd/device
    $ENV{TT_METAL_HOME}/tt_metal/hw/inc/
    $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/tracy
    $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/
    $ENV{TT_METAL_HOME}/tt_metal/hostdevcommon/api/
    $ENV{TT_METAL_HOME}/tt_metal/include

    # TTNN
    $ENV{TT_METAL_HOME}/ttnn
    $ENV{TT_METAL_HOME}/ttnn/api
    $ENV{TT_METAL_HOME}/ttnn/cpp

    # Parent GGML stuff
    ..
)

target_link_directories(ggml-metalium PRIVATE
    ${TT_METAL_BUILD}/lib
    ${TT_METAL_BUILD}/ttnn
    ${TT_METAL_BUILD}/tt_metal
)

# yaml-cpp is not used by the backend sources. Link it if a copy is visible
# (historical CMake required it); otherwise skip. tens's 0.83 tree has only a
# static PIC-uncertain lib under _deps, and no system libyaml-cpp.
# Only a shared lib is safe to pull into libggml-metalium.so. Do not pick up
# tt-metal's _deps static archive (may not be PIC).
find_library(YAML_CPP_LIB yaml-cpp
    HINTS
        ${TT_METAL_BUILD}/lib
        ${TT_METAL_BUILD}/tt_metal
)
if(YAML_CPP_LIB)
    message(STATUS "yaml-cpp: ${YAML_CPP_LIB}")
else()
    message(STATUS "yaml-cpp not found; not linking it (backend sources do not use it)")
endif()

target_link_libraries(ggml-metalium PRIVATE
    # Metalium (tt_stl / tt-umd are separate shared libs in 0.83)
    tt_metal
    tt_stl
    tt-umd
    $<$<BOOL:${YAML_CPP_LIB}>:${YAML_CPP_LIB}>

    # TTNN
    ${TTNNCPP_SO}

    ggml-base
)

if(GGML_METALIUM_EMBED_KERNELS)
    add_library(ggml-metalium-kernels STATIC)
    set(GGML_METALIUM_EMBED_KERNELS
            rope_neox_reader
            rope_neox_compute
            rope_neox_writer
            rope_normal_reader
            rope_normal_compute
            rope_normal_writer
            soft_max_reader
            soft_max_writer
            soft_max_compute
            wkv7_reader
            wkv7_chunked_compute
            wkv7_decodeL_reader
            wkv7_decodeL_compute
            wkv7_writer
            slice_write_folded_dm
            embedding_fold_reader
            embedding_fold_compute
            embedding_fold_writer
            embedding_gather_reader
            embedding_gather_writer
    )
    include(cmake/add_kernel.cmake)
    foreach(kernel IN ITEMS ${GGML_METALIUM_EMBED_KERNELS})
        add_kernel(ggml-metalium-kernels ${kernel})
    endforeach()
    register_kernels(ggml-metalium "${GGML_METALIUM_EMBED_KERNELS}")
    target_link_libraries(ggml-metalium PRIVATE ggml-metalium-kernels)
    target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_EMBED_KERNELS)
    set_target_properties(ggml-metalium-kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ggml-metalium-kernels PRIVATE -Wno-missing-declarations)
endif()


# ttPseudoRowMajor (ttprm): optional fused view/eltwise ops that consume ggml views without
# materializing the reshape relayout. Enabled when $TTPRM_HOME points at the ttPseudoRowMajor
# checkout, or when TTPRM_DIR points directly at its ttprm subdir.
set(TTPRM_DIR "" CACHE PATH "ttPseudoRowMajor ttprm library dir")
set(TTPRM_SOURCE_DIR "")
if(DEFINED ENV{TTPRM_HOME} AND NOT "$ENV{TTPRM_HOME}" STREQUAL "")
    set(TTPRM_SOURCE_DIR "$ENV{TTPRM_HOME}/ttprm")
elseif(TTPRM_DIR)
    set(TTPRM_SOURCE_DIR "${TTPRM_DIR}")
endif()

if(TTPRM_SOURCE_DIR)
    # ttprm's lib subdir links two interface targets (ttmetal/ttnnlib). The real tt-metal/ttnn
    # libraries are already linked into ggml-metalium, so here they only carry include paths +
    # defines for compiling ttprm_ttnn; provide them if the surrounding build hasn't.
    if(NOT TARGET ttmetal)
        add_library(ttmetal INTERFACE)
        target_include_directories(ttmetal INTERFACE
            ${TT_METAL_BUILD}/include
            ${TT_METAL_BUILD}/include/metalium-thirdparty
            $ENV{TT_METAL_HOME}
            $ENV{TT_METAL_HOME}/tt_metal
            $ENV{TT_METAL_HOME}/tt_metal/api
            $ENV{TT_METAL_HOME}/tt_stl
            $ENV{TT_METAL_HOME}/tt_metal/third_party/umd
            $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/tt-umd/api
            $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device
            $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device/api
            $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device/api/umd
            $ENV{TT_METAL_HOME}/tt_metal/third_party/umd/device/api/umd/device
            $ENV{TT_METAL_HOME}/tt_metal/hw/inc/
            $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/tracy
            $ENV{TT_METAL_HOME}/tt_metal/third_party/tracy/public/
            $ENV{TT_METAL_HOME}/tt_metal/hostdevcommon/api/
            $ENV{TT_METAL_HOME}/tt_metal/include
        )
        target_compile_definitions(ttmetal INTERFACE FMT_HEADER_ONLY SPDLOG_FMT_EXTERNAL)
    endif()
    if(NOT TARGET ttnnlib)
        add_library(ttnnlib INTERFACE)
        target_include_directories(ttnnlib INTERFACE
            $ENV{TT_METAL_HOME}/ttnn
            $ENV{TT_METAL_HOME}/ttnn/api
            $ENV{TT_METAL_HOME}/ttnn/cpp
        )
    endif()
    add_subdirectory(${TTPRM_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/ttprm)
    target_compile_features(ttprm_ttnn PRIVATE cxx_std_20)
    # ggml-metalium is a shared library, so the static ttprm_ttnn it absorbs must be PIC.
    set_target_properties(ttprm_ttnn PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(ggml-metalium PRIVATE ttprm_ttnn)
    target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HAVE_TTPRM)
    message(STATUS "ttPseudoRowMajor (ttprm) enabled from ${TTPRM_SOURCE_DIR}")
endif()


target_compile_definitions(
    ggml-metalium PRIVATE
    FMT_HEADER_ONLY
    SPDLOG_FMT_EXTERNAL
)

# Preferred switch is the runtime env GGML_METALIUM_CUSTOM_KERNELS=0 (supports_op
# then declines RoPE / WKV7 / quantized embedding gather so ggml uses CPU).
# This CMake option only changes the default of that switch to off.
option(GGML_METALIUM_HACK_DISABLE_CUSTOM_KERNELS "Default-disable Metalium custom kernels (overridable by GGML_METALIUM_CUSTOM_KERNELS)" OFF)
if(GGML_METALIUM_HACK_DISABLE_CUSTOM_KERNELS)
    target_compile_definitions(ggml-metalium PRIVATE GGML_METALIUM_HACK_CUSTOM_KERNEL_BECAUSE_TT_UPDATED_THE_INTERFACE_AND_I_NEED_TO_FIGURE_OUT_HOW_TO_FIX_TEHM)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsized-deallocation")
endif()

target_precompile_headers(ggml-metalium PRIVATE metalium-pch.hpp)
target_compile_features(ggml-metalium PRIVATE cxx_std_20)
