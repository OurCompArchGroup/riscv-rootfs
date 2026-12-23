NAME = llama-simple

THIS_MAKEFILE := $(abspath $(lastword $(MAKEFILE_LIST)))
APP_DIR := $(patsubst %/,%,$(dir $(THIS_MAKEFILE)))
XSAI_ENV_ROOT ?= $(abspath $(APP_DIR)/../../../..)
XSAI_RESOLVE_RISCV_ENV := $(XSAI_ENV_ROOT)/scripts/resolve-riscv-env.sh

XS_PROJECT_ROOT ?= $(XSAI_ENV_ROOT)
RISCV_ROOTFS_HOME ?= $(XS_PROJECT_ROOT)/firmware/riscv-rootfs
ROOTFS_BUILD_DIR ?= $(RISCV_ROOTFS_HOME)/rootfsimg/build
ROOTFS_INTERPRETER ?= /lib/ld-linux-riscv64-lp64d.so.1
ROOTFS_RPATH ?= /lib
ROOTFS_LINKER_FLAGS ?= -Wl,--dynamic-linker=$(ROOTFS_INTERPRETER) -Wl,-rpath,$(ROOTFS_RPATH)
RISCV ?= /opt/riscv
export PATH := $(RISCV)/bin:$(PATH)

# Source acquisition/version locks belong to the parent workspace. Never select
# another tree just because the canonical source is absent.
# *_HOME remain explicit legacy aliases; *_SRC take precedence.
LLAMA_CPP_DEFAULT_HOME := $(XSAI_ENV_ROOT)/software/llama.cpp
LLAMA_CPP_SRC ?= $(or $(LLAMA_CPP_HOME),$(LLAMA_CPP_DEFAULT_HOME))
override LLAMA_CPP_SRC := $(abspath $(LLAMA_CPP_SRC))
override LLAMA_CPP_HOME := $(LLAMA_CPP_SRC)
GGML_XSAI ?= OFF
ifneq ($(GGML_XSAI),ON)
ifneq ($(GGML_XSAI),OFF)
$(error GGML_XSAI must be ON or OFF)
endif
endif
GGML_XSAI_FUSED_Q8 ?= OFF
GGML_XSAI_PROJECTIONS ?= OFF
ifneq ($(GGML_XSAI_FUSED_Q8),ON)
ifneq ($(GGML_XSAI_FUSED_Q8),OFF)
$(error GGML_XSAI_FUSED_Q8 must be ON or OFF)
endif
endif
ifneq ($(GGML_XSAI_PROJECTIONS),ON)
ifneq ($(GGML_XSAI_PROJECTIONS),OFF)
$(error GGML_XSAI_PROJECTIONS must be ON or OFF)
endif
endif
ifeq ($(GGML_XSAI_FUSED_Q8):$(GGML_XSAI),ON:OFF)
$(error GGML_XSAI_FUSED_Q8 requires GGML_XSAI=ON)
endif
ifeq ($(GGML_XSAI_PROJECTIONS):$(GGML_XSAI_FUSED_Q8),ON:OFF)
$(error GGML_XSAI_PROJECTIONS requires GGML_XSAI_FUSED_Q8=ON)
endif
XSAI_BLAS_PREFIX ?= $(XS_PROJECT_ROOT)/build/xsai-blas/linux/install
override XSAI_BLAS_PREFIX := $(abspath $(XSAI_BLAS_PREFIX))
XSAI_BLAS_DIR := $(XSAI_BLAS_PREFIX)/lib/cmake/xsai-blas

CMAKE ?= cmake
NPROC ?= $(shell nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)
HOST_CC ?= cc
HOST_CXX ?= c++
HOST_NO_CET_FLAG ?= -fcf-protection=none
HOST_CFLAGS ?=
HOST_CXXFLAGS ?=
HOST_EFFECTIVE_CFLAGS := $(strip $(HOST_CFLAGS) $(HOST_NO_CET_FLAG)) -Wno-gnu-zero-variadic-macro-arguments
HOST_EFFECTIVE_CXXFLAGS := $(strip $(HOST_CXXFLAGS) $(HOST_NO_CET_FLAG)) -Wno-gnu-zero-variadic-macro-arguments
QEMU_HOME ?= $(XS_PROJECT_ROOT)/qemu
QEMU_USER_CPU_FLAGS ?= rv64,v=true,vlen=128,h=false,zvfh=true,zvfhmin=true,x-matrix=true,rlen=512,mlen=65536,melen=32

HOST_BUILD_DIR ?= $(APP_DIR)/build-host
TARGET_BUILD_DIR ?= $(APP_DIR)/build-riscv
HOST_TOOLS_STAMP := $(HOST_BUILD_DIR)/.tools-ready
TARGET_TOOLS_STAMP := $(TARGET_BUILD_DIR)/.tools-built
HOST_CONVERT_BIN := $(HOST_BUILD_DIR)/bin/llama-convert-llama2c-to-ggml
HOST_QUANTIZE_BIN := $(HOST_BUILD_DIR)/bin/llama-quantize
HOST_BENCH_BIN := $(HOST_BUILD_DIR)/bin/llama-bench
HOST_BATCHED_BENCH_BIN := $(HOST_BUILD_DIR)/bin/llama-batched-bench
TARGET_SIMPLE_BIN      := $(TARGET_BUILD_DIR)/bin/llama-simple
ROOTFS_SIMPLE_BIN      := $(ROOTFS_BUILD_DIR)/llama-simple
TARGET_SIMPLE_XSAI_BIN := $(TARGET_BUILD_DIR)/bin/llama-simple-xsai
ROOTFS_SIMPLE_XSAI_BIN := $(ROOTFS_BUILD_DIR)/llama-simple-xsai
TARGET_BENCH_BIN       := $(TARGET_BUILD_DIR)/bin/llama-bench
ROOTFS_BENCH_BIN       := $(ROOTFS_BUILD_DIR)/llama-bench
TARGET_BATCHED_BENCH_BIN := $(TARGET_BUILD_DIR)/bin/llama-batched-bench
ROOTFS_BATCHED_BENCH_BIN := $(ROOTFS_BUILD_DIR)/llama-batched-bench
TARGET_TEST_BACKEND_OPS_BIN := $(TARGET_BUILD_DIR)/bin/test-backend-ops
ROOTFS_TEST_BACKEND_OPS_BIN := $(ROOTFS_BUILD_DIR)/test-backend-ops
ROOTFS_WRAPPER := $(ROOTFS_BUILD_DIR)/llama-xsai
ROOTFS_WRAPPER_SRC := $(APP_DIR)/llama-xsai.sh
ROOTFS_MODEL_NAME ?= llama-model.gguf
ROOTFS_MODEL_FILE := $(ROOTFS_BUILD_DIR)/$(ROOTFS_MODEL_NAME)

MODELS_DIR ?= $(APP_DIR)/models
MODEL_PRESET ?= stories15M
STORIES15M_URL ?= https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
STORIES110M_URL ?= https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin
QWEN_CODER_URL ?= https://modelscope.cn/models/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/master/qwen2.5-coder-0.5b-instruct-q8_0.gguf

ifeq ($(MODEL_PRESET),stories15M)
MODEL_KIND ?= llama2c
MODEL_NAME ?= stories15M
MODEL_SOURCE_URL ?= $(STORIES15M_URL)
endif
ifeq ($(MODEL_PRESET),stories110M)
MODEL_KIND ?= llama2c
MODEL_NAME ?= stories110M
MODEL_SOURCE_URL ?= $(STORIES110M_URL)
endif
ifeq ($(MODEL_PRESET),qwen-coder-0.5b)
MODEL_KIND ?= gguf
MODEL_NAME ?= qwen-coder-0.5b
MODEL_SOURCE_URL ?= $(QWEN_CODER_URL)
MODEL_QUANTIZE ?= 0
endif

MODEL_KIND ?= gguf
MODEL_NAME ?= custom-model
MODEL_SOURCE_URL ?=
MODEL_SOURCE_PATH ?=
QUANT_TYPE ?= q8_0
MODEL_QUANTIZE ?= 1
VOCAB_MODEL ?= $(LLAMA_CPP_HOME)/models/ggml-vocab-llama-spm.gguf

ifneq ($(strip $(MODEL_SOURCE_PATH)),)
override MODEL_SOURCE_PATH := $(abspath $(MODEL_SOURCE_PATH))
override MODEL_SOURCE_URL :=
ifeq ($(suffix $(MODEL_SOURCE_PATH)),.gguf)
override MODEL_KIND := gguf
endif
endif

SUPPORTED_MODEL_KINDS := llama2c gguf
ifneq ($(filter $(MODEL_KIND),$(SUPPORTED_MODEL_KINDS)),$(MODEL_KIND))
$(error MODEL_KIND must be one of $(SUPPORTED_MODEL_KINDS))
endif

MODEL_DIR := $(MODELS_DIR)/$(MODEL_NAME)
MODEL_SOURCE_EXT := $(if $(filter llama2c,$(MODEL_KIND)),bin,gguf)
MODEL_SOURCE_BASENAME := $(strip $(if $(MODEL_SOURCE_PATH),$(notdir $(MODEL_SOURCE_PATH)),$(notdir $(MODEL_SOURCE_URL))))
MODEL_SOURCE_FILE := $(MODEL_DIR)/$(if $(MODEL_SOURCE_BASENAME),$(MODEL_SOURCE_BASENAME),$(MODEL_NAME).$(MODEL_SOURCE_EXT))
MODEL_GGUF := $(MODEL_DIR)/$(MODEL_NAME).gguf
MODEL_QUANTIZE_ENABLED := $(if $(filter 1 true TRUE yes YES,$(MODEL_QUANTIZE)),1,)
MODEL_FINAL_FILE := $(MODEL_DIR)/$(MODEL_NAME)-$(QUANT_TYPE).gguf
MODEL_READY_FILE := $(if $(MODEL_QUANTIZE_ENABLED),$(MODEL_FINAL_FILE),$(MODEL_GGUF))

RUN_MODEL ?= $(MODEL_READY_FILE)
RUN_PROMPT ?= Once
RUN_ARGS ?=
TEST_BACKEND ?= $(if $(filter ON,$(GGML_XSAI)),XSAI,CPU)
TEST_BACKEND_OPS_ARGS ?= test -b $(TEST_BACKEND) -o MUL_MAT -p 'type_a=q8_0,type_b=f32,m=64,n=64,k=64,'

RISCV_TRIPLE ?= riscv64-unknown-linux-gnu
RISCV_MARCH ?= rv64gc_zba_zicbop
RISCV_MABI ?= lp64d
GGML_RV_ZVFBFWMA ?= OFF
# cmake cross-compile sysroot: prefer the active env/toolchain sysroot and
# fall back only if nothing else is available.
LLAMA_RISCV_SYSROOT ?= $(strip $(or $(RISCV_SYSROOT),$(QEMU_LD_PREFIX),$(shell [ -x "$(XSAI_RESOLVE_RISCV_ENV)" ] && "$(XSAI_RESOLVE_RISCV_ENV)" sysroot 2>/dev/null || true),$(shell $(RISCV_TRIPLE)-gcc -print-sysroot 2>/dev/null),$(RISCV)/sysroot,/opt/riscv/sysroot))
RISCV_SYSROOT_RESOLVED := $(strip $(or $(RISCV_SYSROOT),$(QEMU_LD_PREFIX),$(shell [ -x "$(XSAI_RESOLVE_RISCV_ENV)" ] && "$(XSAI_RESOLVE_RISCV_ENV)" sysroot 2>/dev/null || true),$(shell $(RISCV_TRIPLE)-gcc -print-sysroot 2>/dev/null),$(RISCV)/sysroot))
ifeq ($(strip $(RISCV_SYSROOT)),)
RISCV_SYSROOT := $(RISCV_SYSROOT_RESOLVED)
endif

HOST_CMAKE_ARGS = \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_C_COMPILER=$(HOST_CC) \
	-DCMAKE_CXX_COMPILER=$(HOST_CXX) \
	-DCMAKE_C_FLAGS="$(HOST_EFFECTIVE_CFLAGS)" \
	-DCMAKE_CXX_FLAGS="$(HOST_EFFECTIVE_CXXFLAGS)" \
	-DGGML_CCACHE=OFF \
	-DGGML_OPENMP=OFF \
	-DGGML_XSAI=OFF \
	-DLLAMA_CURL=OFF \
	-DLLAMA_OPENSSL=OFF \
	-DBUILD_SHARED_LIBS=OFF \
	-DLLAMA_BUILD_TESTS=OFF \
	-DLLAMA_BUILD_SERVER=OFF \
	-DLLAMA_BUILD_TOOLS=ON \
	-DLLAMA_BUILD_EXAMPLES=ON

TARGET_CMAKE_ARGS = \
	-DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_C_FLAGS="-Wno-gnu-zero-variadic-macro-arguments" \
    -DCMAKE_CXX_FLAGS="-Wno-gnu-zero-variadic-macro-arguments"\
	-DCMAKE_TOOLCHAIN_FILE=$(LLAMA_CPP_HOME)/cmake/riscv64-toolchain.cmake \
	-DRISCV_ROOT_PATH=$(LLVM_HOME) \
	-DRISCV_TRIPLE=$(RISCV_TRIPLE) \
	-DRISCV_MARCH=$(RISCV_MARCH) \
	-DRISCV_MABI=$(RISCV_MABI) \
	-DRISCV_USE_LLVM=ON \
	-DGGML_CCACHE=OFF \
	-DGGML_OPENMP=OFF \
	-DLLAMA_CURL=OFF \
	-DLLAMA_OPENSSL=OFF \
	-DBUILD_SHARED_LIBS=OFF \
	-DLLAMA_BUILD_TESTS=ON \
	-DLLAMA_BUILD_SERVER=OFF \
	-DLLAMA_BUILD_TOOLS=ON \
	-DLLAMA_BUILD_EXAMPLES=ON \
	-DGGML_XSAI=$(GGML_XSAI) \
	-DGGML_RV_ZFH=ON \
	-DGGML_RV_ZVFH=ON \
	-DGGML_RV_ZVFBFWMA=$(GGML_RV_ZVFBFWMA) \
	-DGGML_RVV=ON \
	-DCMAKE_EXE_LINKER_FLAGS="$(ROOTFS_LINKER_FLAGS)" \
	-DRISCV_SYSROOT=$(LLAMA_RISCV_SYSROOT)

ifeq ($(GGML_XSAI),ON)
TARGET_CMAKE_ARGS += \
	-DGGML_XSAI_FUSED_Q8=$(GGML_XSAI_FUSED_Q8) \
	-DGGML_XSAI_PROJECTIONS=$(GGML_XSAI_PROJECTIONS) \
	-Dxsai-blas_DIR=$(XSAI_BLAS_DIR)
endif

.DEFAULT_GOAL := $(TARGET_SIMPLE_BIN)

.PHONY: FORCE repo source-ready host-tools riscv target-configure xsai-tests fetch-model convert-model quantize-model \
	prepare-model prepare-stories15m prepare-stories110M install install-model rootfs \
	run-user test-backend-ops-user print-config clean distclean help

FORCE:

help:
	@echo "llama.cpp xsai wrapper"
	@echo "  source-ready / repo: validate selected llama.cpp source; no downloads"
	@echo "  source: LLAMA_CPP_SRC=$(LLAMA_CPP_SRC)"
	@echo "  accelerator: GGML_XSAI=$(GGML_XSAI) (OFF builds CPU only)"
	@echo "  xsai-tests: cross-build test-xsai and test-xsai-gguf (requires GGML_XSAI=ON)"
	@echo "  *_HOME are legacy override aliases; CMake >= 3.24 is required"
	@echo "  make -C firmware/riscv-rootfs/apps/llama.cpp print-config"
	@echo "  make -C firmware/riscv-rootfs/apps/llama.cpp prepare-model"
	@echo "  make -C firmware/riscv-rootfs/apps/llama.cpp prepare-stories110M"
	@echo "  make -C firmware/riscv-rootfs/apps/llama.cpp MODEL_PRESET=custom MODEL_KIND=gguf MODEL_SOURCE_PATH=/path/to/model.gguf MODEL_QUANTIZE=0 install"
	@echo "  make firmware MODEL_PRESET=stories110M"

print-config:
	@echo "LLAMA_CPP_SRC=$(LLAMA_CPP_SRC)"
	@echo "LLAMA_CPP_HOME=$(LLAMA_CPP_HOME)"
	@echo "GGML_XSAI=$(GGML_XSAI)"
	@echo "GGML_XSAI_FUSED_Q8=$(GGML_XSAI_FUSED_Q8)"
	@echo "GGML_XSAI_PROJECTIONS=$(GGML_XSAI_PROJECTIONS)"
	@echo "XSAI_BLAS_PREFIX=$(XSAI_BLAS_PREFIX)"
	@echo "XSAI_BLAS_DIR=$(XSAI_BLAS_DIR)"
	@echo "MODEL_PRESET=$(MODEL_PRESET)"
	@echo "MODEL_KIND=$(MODEL_KIND)"
	@echo "MODEL_NAME=$(MODEL_NAME)"
	@echo "MODEL_SOURCE_URL=$(MODEL_SOURCE_URL)"
	@echo "MODEL_SOURCE_PATH=$(MODEL_SOURCE_PATH)"
	@echo "MODEL_SOURCE_FILE=$(MODEL_SOURCE_FILE)"
	@echo "MODEL_GGUF=$(MODEL_GGUF)"
	@echo "MODEL_FINAL_FILE=$(MODEL_FINAL_FILE)"
	@echo "MODEL_READY_FILE=$(MODEL_READY_FILE)"
	@echo "ROOTFS_MODEL_FILE=$(ROOTFS_MODEL_FILE)"
	@echo "MODEL_QUANTIZE=$(MODEL_QUANTIZE)"
	@echo "QUANT_TYPE=$(QUANT_TYPE)"
	@echo "RISCV_SYSROOT=$(RISCV_SYSROOT)"
	@echo "LLAMA_RISCV_SYSROOT=$(LLAMA_RISCV_SYSROOT)"
	@echo "GGML_RV_ZVFBFWMA=$(GGML_RV_ZVFBFWMA)"
	@echo "QEMU_USER_CPU_FLAGS=$(QEMU_USER_CPU_FLAGS)"

repo: source-ready

source-ready:
	@if [ ! -f "$(LLAMA_CPP_HOME)/CMakeLists.txt" ]; then \
		echo "error: llama.cpp source not found at $(LLAMA_CPP_HOME)" >&2; \
		echo "hint: acquire the locked source at $(LLAMA_CPP_DEFAULT_HOME) via the parent workspace, or set LLAMA_CPP_SRC=/path/to/llama.cpp explicitly" >&2; \
		exit 1; \
	fi

$(MODELS_DIR):
	mkdir -p $@

$(MODEL_DIR): | $(MODELS_DIR)
	mkdir -p $@

$(ROOTFS_BUILD_DIR):
	mkdir -p $@

.PHONY: host-configure target-configure host-tools

host-configure: | source-ready
	@fresh=; \
	if [ -f "$(HOST_BUILD_DIR)/CMakeCache.txt" ]; then \
		cached_c_flags=$$(grep '^CMAKE_C_FLAGS:STRING=' "$(HOST_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_cxx_flags=$$(grep '^CMAKE_CXX_FLAGS:STRING=' "$(HOST_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_openssl=$$(grep '^LLAMA_OPENSSL:BOOL=' "$(HOST_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		expected_c_flags='$(HOST_EFFECTIVE_CFLAGS)'; \
		expected_cxx_flags='$(HOST_EFFECTIVE_CXXFLAGS)'; \
		expected_openssl='OFF'; \
		if grep -Eq 'CMAKE_(C|CXX)_COMPILER:FILEPATH=.*/riscv64-.*-(gcc|g\+\+)' "$(HOST_BUILD_DIR)/CMakeCache.txt" || \
		   [ "$$cached_c_flags" != "$$expected_c_flags" ] || \
		   [ "$$cached_cxx_flags" != "$$expected_cxx_flags" ] || \
		   [ "$$cached_openssl" != "$$expected_openssl" ]; then \
			echo "Reconfiguring llama.cpp host build with native compilers and host flags..."; \
			fresh=--fresh; \
		fi; \
	fi; \
	$(CMAKE) $$fresh -S $(LLAMA_CPP_HOME) -B $(HOST_BUILD_DIR) $(HOST_CMAKE_ARGS)


$(HOST_CONVERT_BIN): source-ready $(THIS_MAKEFILE) $(wildcard $(LLAMA_CPP_HOME)/CMakeLists.txt)
	@$(MAKE) --no-print-directory host-configure
	@$(CMAKE) --build $(HOST_BUILD_DIR) --target llama-convert-llama2c-to-ggml llama-quantize llama-bench llama-batched-bench -j$(NPROC)
	@touch "$(HOST_TOOLS_STAMP)"
	@test -x "$@"

$(HOST_QUANTIZE_BIN): $(HOST_CONVERT_BIN)
	@test -x "$@"

$(HOST_BENCH_BIN) $(HOST_BATCHED_BENCH_BIN): $(HOST_CONVERT_BIN)
	@test -x "$@"

host-tools: $(HOST_CONVERT_BIN) $(HOST_QUANTIZE_BIN) $(HOST_BENCH_BIN) $(HOST_BATCHED_BENCH_BIN)

$(TARGET_TOOLS_STAMP): target-configure
	@$(CMAKE) --build $(TARGET_BUILD_DIR) --target llama-simple llama-simple-xsai llama-bench llama-batched-bench test-backend-ops -j$(NPROC)
	@touch $@

ifeq ($(GGML_XSAI),ON)
xsai-tests: target-configure
	@$(CMAKE) --build "$(TARGET_BUILD_DIR)" --target test-xsai test-xsai-gguf -j$(NPROC)
	@test -x "$(TARGET_BUILD_DIR)/bin/test-xsai" && test -x "$(TARGET_BUILD_DIR)/bin/test-xsai-gguf"
else
xsai-tests:
	@echo "error: xsai-tests requires GGML_XSAI=ON" >&2; exit 1
endif

target-configure: | source-ready
	@if [ -z "$(LLVM_HOME)" ]; then \
		echo "error: LLVM_HOME is not set" >&2; \
		exit 1; \
	fi
	@if [ ! -x "$(LLVM_HOME)/bin/clang" ]; then \
		echo "error: clang not found at $(LLVM_HOME)/bin/clang" >&2; \
		exit 1; \
	fi
ifeq ($(GGML_XSAI),ON)
	@test -f "$(LLAMA_CPP_SRC)/ggml/src/ggml-xsai/CMakeLists.txt" || \
		{ echo "error: selected llama.cpp lacks ggml-xsai" >&2; exit 1; }
ifeq ($(GGML_XSAI_PROJECTIONS),ON)
	@test -f "$(XSAI_BLAS_PREFIX)/include/xsai/projections.hpp" || \
		{ echo "error: selected xsai-blas lacks projections.hpp" >&2; exit 1; }
endif
	@if [ ! -f "$(XSAI_BLAS_DIR)/xsai-blas-config.cmake" ]; then \
		echo "error: xsai-blas CMake package not found at $(XSAI_BLAS_DIR)" >&2; \
		echo "hint: build and install xsai-blas, or set XSAI_BLAS_PREFIX=/path/to/install" >&2; \
		exit 1; \
	fi
endif
	@fresh=; \
	if [ -f "$(TARGET_BUILD_DIR)/CMakeCache.txt" ]; then \
		if [ ! -f "$(TARGET_BUILD_DIR)/Makefile" ]; then \
			echo "Reconfiguring incomplete llama.cpp RISC-V build directory..."; \
			fresh=--fresh; \
		fi; \
		cached_sysroot=$$(grep '^RISCV_SYSROOT:PATH=' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_build_tools=$$(grep '^LLAMA_BUILD_TOOLS:BOOL=' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_build_tests=$$(grep '^LLAMA_BUILD_TESTS:BOOL=' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_openssl=$$(grep '^LLAMA_OPENSSL:BOOL=' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_ggml_xsai=$$(grep '^GGML_XSAI:BOOL=' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_llama_src=$$(grep '^CMAKE_HOME_DIRECTORY:INTERNAL=' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | cut -d= -f2-); \
		cached_xsai_blas_dir=$$(grep '^xsai-blas_DIR:' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		cached_zvfbfwma=$$(grep '^GGML_RV_ZVFBFWMA:BOOL=' "$(TARGET_BUILD_DIR)/CMakeCache.txt" | head -n1 | cut -d= -f2-); \
		expected_build_tools='ON'; \
		expected_build_tests='ON'; \
		expected_openssl='OFF'; \
		expected_ggml_xsai='$(GGML_XSAI)'; \
		expected_xsai_blas_dir='$(if $(filter ON,$(GGML_XSAI)),$(XSAI_BLAS_DIR),)'; \
		expected_zvfbfwma='$(GGML_RV_ZVFBFWMA)'; \
		if [ "$$cached_llama_src" != "$(realpath $(LLAMA_CPP_HOME))" ] || \
		   [ "$$cached_sysroot" != "$(LLAMA_RISCV_SYSROOT)" ] || \
		   [ "$$cached_build_tools" != "$$expected_build_tools" ] || \
		   [ "$$cached_build_tests" != "$$expected_build_tests" ] || \
		   [ "$$cached_openssl" != "$$expected_openssl" ] || \
		   [ "$$cached_ggml_xsai" != "$$expected_ggml_xsai" ] || \
		   { [ -n "$$expected_xsai_blas_dir" ] && [ "$$cached_xsai_blas_dir" != "$$expected_xsai_blas_dir" ]; } || \
		   [ "$$cached_zvfbfwma" != "$$expected_zvfbfwma" ]; then \
			echo "Reconfiguring llama.cpp RISC-V build due to cache mismatch..."; \
			fresh=--fresh; \
		fi; \
	fi; \
	$(CMAKE) $$fresh -S $(LLAMA_CPP_HOME) -B $(TARGET_BUILD_DIR) $(TARGET_CMAKE_ARGS)
ifeq ($(GGML_XSAI_PROJECTIONS),ON)
	@grep -Fxq 'GGML_XSAI_PROJECTIONS:BOOL=ON' "$(TARGET_BUILD_DIR)/CMakeCache.txt" && \
		grep -Fxq 'GGML_XSAI_FUSED_Q8:BOOL=ON' "$(TARGET_BUILD_DIR)/CMakeCache.txt" || \
		{ echo "error: selected llama.cpp lacks GGML_XSAI_PROJECTIONS or GGML_XSAI_FUSED_Q8" >&2; exit 1; }
endif

$(TARGET_SIMPLE_BIN) $(TARGET_SIMPLE_XSAI_BIN) $(TARGET_BENCH_BIN) $(TARGET_BATCHED_BENCH_BIN) $(TARGET_TEST_BACKEND_OPS_BIN): $(TARGET_TOOLS_STAMP)
	@test -x "$@"

riscv: $(TARGET_SIMPLE_BIN) $(TARGET_SIMPLE_XSAI_BIN) $(TARGET_BENCH_BIN) $(TARGET_BATCHED_BENCH_BIN) $(TARGET_TEST_BACKEND_OPS_BIN)

ifneq ($(strip $(MODEL_SOURCE_PATH)),)
$(MODEL_SOURCE_FILE): FORCE | $(MODEL_DIR)
else
$(MODEL_SOURCE_FILE): | $(MODEL_DIR)
endif
	@if [ -n "$(MODEL_SOURCE_PATH)" ]; then \
		src="$(MODEL_SOURCE_PATH)"; \
		dst="$(abspath $@)"; \
		if [ ! -f "$$src" ]; then \
			echo "error: model source path not found: $$src" >&2; \
			exit 1; \
		fi; \
		if [ "$$src" != "$$dst" ] && { [ ! -f "$@" ] || ! cmp -s "$$src" "$@"; }; then \
			cp -Lf "$$src" "$@"; \
		fi; \
	elif [ -n "$(MODEL_SOURCE_URL)" ]; then \
		if command -v curl >/dev/null 2>&1; then \
			curl -L --fail -o "$@" "$(MODEL_SOURCE_URL)"; \
		elif command -v wget >/dev/null 2>&1; then \
			wget -O "$@" "$(MODEL_SOURCE_URL)"; \
		else \
			echo "error: neither curl nor wget is available" >&2; \
			exit 1; \
		fi; \
	else \
		echo "error: set MODEL_SOURCE_URL or MODEL_SOURCE_PATH" >&2; \
		exit 1; \
	fi

ifeq ($(MODEL_KIND),llama2c)
$(MODEL_GGUF): $(MODEL_SOURCE_FILE) $(HOST_CONVERT_BIN)
	@if [ ! -f "$(VOCAB_MODEL)" ]; then \
		echo "error: vocab model not found at $(VOCAB_MODEL)" >&2; \
		exit 1; \
	fi
	@if [ ! -f "$@" ] || [ "$@" -ot "$(MODEL_SOURCE_FILE)" ] || [ "$@" -ot "$(VOCAB_MODEL)" ] || [ "$@" -ot "$(HOST_CONVERT_BIN)" ]; then \
		$(HOST_CONVERT_BIN) \
			--copy-vocab-from-model $(VOCAB_MODEL) \
			--llama2c-model $(MODEL_SOURCE_FILE) \
			--llama2c-output-model $(MODEL_GGUF); \
	fi
else
ifneq ($(abspath $(MODEL_SOURCE_FILE)),$(abspath $(MODEL_GGUF)))
$(MODEL_GGUF): $(MODEL_SOURCE_FILE) $(if $(MODEL_SOURCE_PATH),FORCE)
	@if [ "$(abspath $(MODEL_SOURCE_FILE))" != "$(abspath $(MODEL_GGUF))" ] && { [ ! -f "$@" ] || ! cmp -s "$(MODEL_SOURCE_FILE)" "$@"; }; then \
		cp -Lf $(MODEL_SOURCE_FILE) $(MODEL_GGUF); \
	fi
endif
endif

ifeq ($(MODEL_QUANTIZE_ENABLED),1)
$(MODEL_FINAL_FILE): $(MODEL_GGUF) $(HOST_QUANTIZE_BIN)
	@if [ ! -f "$@" ] || [ "$@" -ot "$(MODEL_GGUF)" ] || [ "$@" -ot "$(HOST_QUANTIZE_BIN)" ]; then \
		$(HOST_QUANTIZE_BIN) $(MODEL_GGUF) $(MODEL_FINAL_FILE) $(QUANT_TYPE); \
	fi
endif

fetch-model: $(MODEL_SOURCE_FILE)
convert-model: $(MODEL_GGUF)
quantize-model: $(MODEL_FINAL_FILE)
prepare-model: $(MODEL_READY_FILE)

prepare-stories15m: MODEL_PRESET = stories15M
prepare-stories15m: prepare-model

prepare-stories110M: MODEL_PRESET = stories110M
prepare-stories110M: prepare-model

define install_rootfs_bin
@mkdir -p $(ROOTFS_BUILD_DIR)
@if [ ! -f "$(2)" ] || ! cmp -s "$(1)" "$(2)"; then \
	cp -Lf $(1) $(2); \
fi
@interp=$$(readelf -l "$(2)" 2>/dev/null | sed -n 's/.*Requesting program interpreter: \(.*\)]/\1/p'); \
if [ -n "$$interp" ] && [ "$$interp" != "$(ROOTFS_INTERPRETER)" ]; then \
	if ! command -v patchelf >/dev/null 2>&1; then \
		echo "error: patchelf is required to rewrite interpreter $$interp -> $(ROOTFS_INTERPRETER)" >&2; \
		echo "hint: prefer building with ROOTFS_LINKER_FLAGS='$(ROOTFS_LINKER_FLAGS)' so patching is unnecessary" >&2; \
		exit 1; \
	fi; \
	patchelf --set-interpreter $(ROOTFS_INTERPRETER) --set-rpath "$(ROOTFS_RPATH)" "$(2)"; \
fi
endef

$(ROOTFS_SIMPLE_BIN): $(TARGET_SIMPLE_BIN)
	$(call install_rootfs_bin,$(TARGET_SIMPLE_BIN),$(ROOTFS_SIMPLE_BIN))

$(ROOTFS_SIMPLE_XSAI_BIN): $(TARGET_SIMPLE_XSAI_BIN)
	$(call install_rootfs_bin,$(TARGET_SIMPLE_XSAI_BIN),$(ROOTFS_SIMPLE_XSAI_BIN))

$(ROOTFS_BENCH_BIN): $(TARGET_BENCH_BIN)
	$(call install_rootfs_bin,$(TARGET_BENCH_BIN),$(ROOTFS_BENCH_BIN))

$(ROOTFS_BATCHED_BENCH_BIN): $(TARGET_BATCHED_BENCH_BIN)
	$(call install_rootfs_bin,$(TARGET_BATCHED_BENCH_BIN),$(ROOTFS_BATCHED_BENCH_BIN))

$(ROOTFS_TEST_BACKEND_OPS_BIN): $(TARGET_TEST_BACKEND_OPS_BIN)
	$(call install_rootfs_bin,$(TARGET_TEST_BACKEND_OPS_BIN),$(ROOTFS_TEST_BACKEND_OPS_BIN))

$(ROOTFS_WRAPPER): $(ROOTFS_WRAPPER_SRC)
	@mkdir -p $(ROOTFS_BUILD_DIR)
	install -m 755 $(ROOTFS_WRAPPER_SRC) $@

$(ROOTFS_MODEL_FILE): FORCE $(MODEL_READY_FILE) | $(ROOTFS_BUILD_DIR)
	@if [ ! -f "$@" ] || ! cmp -s "$(MODEL_READY_FILE)" "$@"; then \
		install -m 644 $(MODEL_READY_FILE) $(ROOTFS_MODEL_FILE); \
	fi

install-model: $(ROOTFS_MODEL_FILE)

install: $(ROOTFS_SIMPLE_BIN) $(ROOTFS_SIMPLE_XSAI_BIN) $(ROOTFS_BENCH_BIN) $(ROOTFS_BATCHED_BENCH_BIN) $(ROOTFS_TEST_BACKEND_OPS_BIN) $(ROOTFS_WRAPPER) install-model

rootfs: install

run-user: $(TARGET_SIMPLE_BIN) $(RUN_MODEL)
	@if [ ! -x "$(QEMU_HOME)/build/qemu-riscv64" ]; then \
		echo "error: qemu-riscv64 not found at $(QEMU_HOME)/build/qemu-riscv64" >&2; \
		exit 1; \
	fi
	@if [ ! -f "$(RUN_MODEL)" ]; then \
		echo "error: model not found at $(RUN_MODEL)" >&2; \
		exit 1; \
	fi
	@if [ -z "$(RISCV_SYSROOT)" ]; then \
		echo "error: RISCV_SYSROOT is empty; ensure riscv64-unknown-linux-gnu-gcc -print-sysroot works" >&2; \
		exit 1; \
	fi
	$(if $(filter ON,$(GGML_XSAI)),XSAI_ALLOC_MODE=anon) $(QEMU_HOME)/build/qemu-riscv64 -cpu $(QEMU_USER_CPU_FLAGS) -L $(RISCV_SYSROOT) $(TARGET_SIMPLE_BIN) -m $(RUN_MODEL) $(RUN_ARGS) "$(RUN_PROMPT)"

test-backend-ops-user: $(TARGET_TEST_BACKEND_OPS_BIN)
	@if [ ! -x "$(QEMU_HOME)/build/qemu-riscv64" ]; then \
		echo "error: qemu-riscv64 not found at $(QEMU_HOME)/build/qemu-riscv64" >&2; \
		exit 1; \
	fi
	@if [ -z "$(RISCV_SYSROOT)" ]; then \
		echo "error: RISCV_SYSROOT is empty; ensure riscv64-unknown-linux-gnu-gcc -print-sysroot works" >&2; \
		exit 1; \
	fi
	@log="$(TARGET_BUILD_DIR)/test-backend-ops.log"; \
	$(if $(filter ON,$(GGML_XSAI)),XSAI_ALLOC_MODE=anon) "$(QEMU_HOME)/build/qemu-riscv64" -cpu "$(QEMU_USER_CPU_FLAGS)" \
		-L "$(RISCV_SYSROOT)" "$(TARGET_TEST_BACKEND_OPS_BIN)" $(TEST_BACKEND_OPS_ARGS) >"$$log" 2>&1 || \
		{ status=$$?; cat "$$log"; exit $$status; }; \
	cat "$$log"; grep -q 'Backend $(TEST_BACKEND): .*OK' "$$log" && \
		grep -Eq '^[[:space:]]+[1-9][0-9]*/[1-9][0-9]* tests passed' "$$log"

clean:
	rm -rf $(HOST_BUILD_DIR) $(TARGET_BUILD_DIR)
	rm -f $(ROOTFS_SIMPLE_BIN) $(ROOTFS_SIMPLE_XSAI_BIN) $(ROOTFS_BENCH_BIN) $(ROOTFS_BATCHED_BENCH_BIN) $(ROOTFS_TEST_BACKEND_OPS_BIN) $(ROOTFS_WRAPPER) $(ROOTFS_MODEL_FILE)

distclean: clean
	rm -rf $(MODELS_DIR)
