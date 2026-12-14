NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: squiggle_gpu

squiggle_gpu: squiggle_gpu.cu
	$(NVCC) $(CXXFLAGS) squiggle_gpu.cu -o squiggle_gpu

clean:
	rm -f squiggle_gpu *.bin
