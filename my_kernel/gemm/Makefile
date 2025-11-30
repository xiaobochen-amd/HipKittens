# Compiler
GPU_TARGET=CDNA4

TARGET=my_kernel
SRC=hgemm_gfx950.cpp

# HIP variables
ROCM_INSTALL_DIR := $(ROCM_PATH)
HIP_INCLUDE_DIR  := /opt/rocm/include/hip

HIPCXX ?= /opt/rocm/bin/hipcc

# Compiler flags based on GPU target
ifeq ($(GPU_TARGET),CDNA2)
HIPFLAGS+= -DKITTENS_CDNA2 --offload-arch=gfx90a
else ifeq ($(GPU_TARGET),CDNA3)
HIPFLAGS+= -DKITTENS_CDNA3 --offload-arch=gfx942
else ifeq ($(GPU_TARGET),CDNA4)
HIPFLAGS+= -DKITTENS_CDNA4 --offload-arch=gfx950
endif

# Common variables and flags
CXX_STD   := c++20
ICXXFLAGS := -std=$(CXX_STD)
ICPPFLAGS := -I$(HIP_INCLUDE_DIR)
ILDFLAGS  :=
ILDLIBS   :=

CXXFLAGS ?= -Wall -Wextra
CXXFLAGS := -w

ICXXFLAGS += $(CXXFLAGS) 
ICPPFLAGS += $(CPPFLAGS)
ILDFLAGS  += $(LDFLAGS)
ILDLIBS   += $(LDLIBS)

# Python and PyTorch flags
PY_LDFLAGS := $(shell python3-config --ldflags | sed 's/-lcrypt//g')
PYBIND11_INCLUDES := $(shell python3 -m pybind11 --includes)
TORCH_INCLUDES := $(shell python3 -c "from torch.utils.cpp_extension import include_paths; print(' '.join(['-I' + p for p in include_paths()]))")
TORCH_LIB_PATH := $(shell python3 -c "from torch.utils.cpp_extension import library_paths; print(' '.join(['-L' + p for p in library_paths()]))")
TORCH_LIBS := -ltorch -ltorch_python -lc10 -lc10_hip

# Add ThunderKittens include if needed (optional, comment out if not using kittens)
ifdef THUNDERKITTENS_ROOT
ICPPFLAGS += -I${THUNDERKITTENS_ROOT}/include -I${THUNDERKITTENS_ROOT}/prototype
endif

ICXXFLAGS += $(PY_LDFLAGS)
ICXXFLAGS += $(PYBIND11_INCLUDES) $(TORCH_INCLUDES) -shared -fPIC -Rpass-analysis=kernel-resource-usage
ILDFLAGS += $(TORCH_LIB_PATH)
ILDLIBS += $(TORCH_LIBS)

# Default target
all: $(TARGET)

$(TARGET): $(SRC)
	$(HIPCXX) $(SRC) $(HIPFLAGS) $(ICXXFLAGS) $(ICPPFLAGS) $(ILDFLAGS) $(ILDLIBS) \
	    -o $(TARGET)$(shell python3-config --extension-suffix) 

# Clean target
clean:
	rm -f $(TARGET)$(shell python3-config --extension-suffix)

.PHONY: all clean

