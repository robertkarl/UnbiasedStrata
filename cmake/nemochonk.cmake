# Included by the dedicated llama.cpp build after project(). Apply per-file
# flags in ggml-cuda's directory without editing the pinned checkout.
function(strata_chonk_cuda)
    if(NOT TARGET ggml-cuda)
        return()
    endif()
    get_target_property(cuda_dir ggml-cuda SOURCE_DIR)
    get_directory_property(cuda_id DIRECTORY "${cuda_dir}" DEFINITION CMAKE_CUDA_COMPILER_ID)
    get_directory_property(cuda_version DIRECTORY "${cuda_dir}" DEFINITION CMAKE_CUDA_COMPILER_VERSION)
    if(cuda_id STREQUAL "NVIDIA" AND cuda_version VERSION_LESS 12.5
       AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
        # nvcc 12.4 cannot parse GCC 13's AMX builtins via immintrin.h.
        set_property(SOURCE "${cuda_dir}/internal-ops.cu" TARGET_DIRECTORY ggml-cuda
                     APPEND PROPERTY COMPILE_DEFINITIONS _AMXTILEINTRIN_H_INCLUDED)
    endif()
    # Preserve ggml's generic dispatch as the fallback for prefill, replay,
    # other shapes, and configurations without the opt-in decode kernel.
    set_property(SOURCE "${cuda_dir}/gated_delta_net.cu" TARGET_DIRECTORY ggml-cuda
                 PROPERTY HEADER_FILE_ONLY ON)
    target_sources(ggml-cuda PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/nemochonk/gdp.cu")
endfunction()
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    cmake_language(DEFER CALL strata_chonk_cuda)
endif()
