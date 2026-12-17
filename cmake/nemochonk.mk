# Keep the preview model's ggml ABI out of the other engines. CHONK_GPU
# selects a toolkit target independently of Poly's CUDA_ARCHS and flags.
CHONK_GPU ?= auto
CHONK_ARCH_3090ti := 86
CHONK_ARCH_a6000 := 86
CHONK_ARCH_4090 := 89
CHONK_ARCH_ada := 89
CHONK_ARCH_blackwell := 120
CHONK_ARCH_ampere-ada := 86;89
CHONK_ARCH := $(CHONK_ARCH_$(CHONK_GPU))
CHONK_CUDA ?= $(if $(CHONK_ARCH),ON,$(if $(filter auto,$(CHONK_GPU)),$(if $(NVCC),ON,OFF),OFF))
CHONK_METAL := $(if $(filter metal,$(CHONK_GPU)),ON,$(if $(filter auto,$(CHONK_GPU)),$(if $(filter Darwin,$(shell uname -s)),ON,OFF),OFF))
CHONK_DIR := $(BUILD_DIR)-chonk
CHONK_CTX ?= 8192
# Measured on a 12-vCPU 3090 Ti host. Leave other machines on auto threads.
CHONK_MARGIN ?= $(if $(filter 3090ti,$(CHONK_GPU)),768,1536)
CHONK_THREADS ?= $(if $(filter 3090ti,$(CHONK_GPU)),-t 10 -tb 12 -ub 384)
# Fixed placement measured with Nano IQ2_S, one slot and a dedicated 24 GiB card.
# This cache contains weights only. A miss uploads the selected expert.
CHONK_PLACEMENT ?= fit
CHONK_PLACE_fit = --fit on --fit-target $(CHONK_MARGIN)
CHONK_PLACE_cache = --fit off -ngl all -ncmoe 13 --moe-cache-mib 2048
CHONK_PORT ?= 8080
CHONK_TEMPLATE := third_party/nemochonk/models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja

.PHONY: nemochonk test-nemochonk run-nemochonk check-nemochonk
check-nemochonk:
	@test -n "$(CHONK_PLACE_$(CHONK_PLACEMENT))" || { echo "Use CHONK_PLACEMENT=fit or cache"; exit 2; }
	@test -n "$(filter auto cpu metal,$(CHONK_GPU))$(CHONK_ARCH)" || { echo "Unknown CHONK_GPU=$(CHONK_GPU)"; exit 2; }
	@test -z "$(CHONK_ARCH)" || test "$(CHONK_CUDA)" = ON || { echo "CUDA required for $(CHONK_GPU)"; exit 2; }
	@test "$(CHONK_METAL)" != ON || test "$$(uname -s)" = Darwin || { echo "Metal requires Darwin"; exit 2; }
ifeq ($(CHONK_CUDA),ON)
	@test -x "$(NVCC)" || { echo "Set NVCC to the CUDA compiler path"; exit 2; }
	@for arch in $(subst ;, ,$(CHONK_ARCH)); do \
	    "$(NVCC)" --list-gpu-arch | grep -qx "compute_$$arch" || { echo "nvcc lacks compute_$$arch for $(CHONK_GPU)"; exit 2; }; \
	done
endif

nemochonk: check-nemochonk frontend
	cmake -S third_party/nemochonk -B $(CHONK_DIR) -DCMAKE_BUILD_TYPE=Release \
	    -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
	    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
	    -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_CUDA=$(CHONK_CUDA) -DGGML_METAL=$(CHONK_METAL) \
	    -DCMAKE_PROJECT_INCLUDE=$(abspath cmake/nemochonk.cmake) \
	    $(if $(CHONK_ARCH),"-DCMAKE_CUDA_ARCHITECTURES=$(CHONK_ARCH)",-UCMAKE_CUDA_ARCHITECTURES) \
	    $(if $(filter ON,$(CHONK_CUDA)),-DCMAKE_CUDA_COMPILER=$(NVCC) $(COMPILER_FLAGS)) $(CHONK_CMAKE_EXTRA)
	cmake --build $(CHONK_DIR) --target llama-server -j $(JOBS)
	cmake -E copy_if_different $(CHONK_DIR)/bin/llama-server $(BUILD_DIR)-frontend/bin/strata-nemochonk

test-nemochonk: nemochonk
	python3 frontend/tests/nemochonk.py $(BUILD_DIR)-frontend/bin/unbiased-strata

# Automatic fitting remains the default on shared and display GPUs.
run-nemochonk: nemochonk
	@test -f "$(MODEL)" || { echo "Set MODEL to the local GGUF (first shard for a split model)"; exit 2; }
	$(BUILD_DIR)-frontend/bin/unbiased-strata --engine strata-nemochonk -m "$(MODEL)" \
	    --chat-template-file $(CHONK_TEMPLATE) -np 1 -c $(CHONK_CTX) $(CHONK_PLACE_$(CHONK_PLACEMENT)) \
	    $(CHONK_THREADS) --host 127.0.0.1 --port $(CHONK_PORT)

# The ggml comparison instantiates the same baseline CUDA kernel as the
# pinned checkout. --gc-sections drops its unneeded host dispatch functions.
.PHONY: test-nemochonk-gdp
test-nemochonk-gdp: nemochonk
	@test "$(CHONK_CUDA)" = ON && test -n "$(HOSTCXX)" || { echo "Requires CUDA and a compatible GCC host compiler"; exit 2; }
	$(NVCC) -ccbin $(HOSTCXX) -O3 -std=c++17 -use_fast_math -arch=native \
	    -DCHONK_COMPARE_GGML -Ithird_party/nemochonk/ggml/src -Ithird_party/nemochonk/ggml/include \
	    -Xcompiler=-ffunction-sections -Xlinker=--gc-sections tests/nemochonk_gdp.cu \
	    $(CHONK_DIR)/ggml/src/libggml-base.a -lgomp -o $(CHONK_DIR)/gdp-test
	$(CHONK_DIR)/gdp-test
