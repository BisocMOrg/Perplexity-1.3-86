NVCC      ?= nvcc
SM        ?= 86
CXX_ARCH  ?= native
OUT       ?= build/pplx-decider-server

NVCC_FLAGS := -O3 -std=c++20 \
              -gencode arch=compute_$(SM),code=sm_$(SM) \
              -Iinclude \
              -Xcompiler "-O3 -march=$(CXX_ARCH) -pthread"

LIBS := -lcublas -lcudart -lpcre2-8 -lutf8proc -ljpeg -lpng -lwebp -lpthread

HEADERS := $(wildcard include/pplx86/*.hpp include/pplx86/*.cuh include/pplx86/kernels/*.cuh)

.PHONY: all clean

all: $(OUT)

$(OUT): src/main.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) src/main.cu $(LIBS) -o $@

clean:
	rm -rf build
