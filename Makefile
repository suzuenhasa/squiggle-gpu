NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: squiggle-gpu

squiggle-gpu: squiggle_gpu.cu
	$(NVCC) $(CXXFLAGS) squiggle_gpu.cu -o squiggle-gpu

clean:
	rm -f squiggle-gpu *.bin
