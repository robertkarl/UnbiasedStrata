# Keep the preview model's ggml ABI out of the other engines.
CHONK_CUDA ?= $(if $(NVCC),ON,OFF)
CHONK_DIR := $(BUILD_DIR)-chonk
.PHONY: nemochonk test-nemochonk
nemochonk: frontend
	cmake -S third_party/nemochonk -B $(CHONK_DIR) -DCMAKE_BUILD_TYPE=Release \
	    -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
	    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
	    -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=$(CHONK_CUDA) $(CHONK_CMAKE_EXTRA)
	cmake --build $(CHONK_DIR) --target llama-server -j $(JOBS)
	cmake -E copy_if_different $(CHONK_DIR)/bin/llama-server $(BUILD_DIR)-frontend/bin/strata-nemochonk

test-nemochonk: nemochonk
	python3 frontend/tests/nemochonk.py $(BUILD_DIR)-frontend/bin/unbiased-strata
