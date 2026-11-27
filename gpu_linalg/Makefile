# make        -> builds gemm/gemm, gemv/gemv, transpose/transpose
# make run    -> runs all three and saves output to <op>/output/<op>_output.txt
# make ARCH=sm_70 for a different GPU (default sm_80 = A30)
ARCH ?= sm_80
NVCC ?= nvcc
FLAGS = -O3 -std=c++14 -arch=$(ARCH)

all: gemm/gemm gemv/gemv transpose/transpose

gemm/gemm: gemm/gemm.cu
	$(NVCC) $(FLAGS) $< -o $@

gemv/gemv: gemv/gemv.cu
	$(NVCC) $(FLAGS) $< -o $@

transpose/transpose: transpose/transpose.cu
	$(NVCC) $(FLAGS) $< -o $@

run: all
	cd gemm && ./gemm | tee output/gemm_output.txt
	cd gemv && ./gemv | tee output/gemv_output.txt
	cd transpose && ./transpose | tee output/transpose_output.txt

clean:
	rm -f gemm/gemm gemv/gemv transpose/transpose
