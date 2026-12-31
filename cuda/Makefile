NVCC ?= nvcc
ARCH ?= native
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -Xcompiler -Wall

all: unison_cuda

unison_cuda: unison_cuda.cu phase2_kernels.cuh cuda_os_abi.h
	$(NVCC) $(NVCCFLAGS) -o $@ unison_cuda.cu

clean:
	rm -f unison_cuda

.PHONY: all clean
