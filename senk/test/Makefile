NVCC  := nvcc
CXX   := g++
FLAGS := -std=c++20 -O3 -arch=sm_80 --extended-lambda --expt-relaxed-constexpr
CXX_FLAGS := -Xcompiler="-std=c++20 -O3 -fopenmp -Wall -Wextra"
INCL  := ../../

EXEC := bin/pack16.out bin/cusell16.out bin/cucsr16.out \
        bin/cucoo16.out bin/cubsr2-16.out bin/cubsr4-16.out
EXEC += bin/pack32.out bin/cusell32.out bin/cusell1632.out \
        bin/cusellbf1632.out
EXEC += bin/cg.out bin/iocge8my.out \
        bin/iocg64.out bin/iocg32.out bin/iocg16.out
EXEC += bin/gmres.out bin/f3r64.out bin/f3r16.out bin/f3rpack.out

all: $(EXEC) 

bin:
	mkdir -p bin

bin/pack16.out: hook_main.cu ../../spmv/pack16.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../spmv/pack16.cu\" \
	$(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/pack32.out: hook_main.cu ../../spmv/pack32.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../spmv/pack32.cu\" \
	$(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/cusell%.out: hook_main.cu ../../spmv/cusell.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../spmv/cusell.cu\" \
	-DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cucsr%.out: hook_main.cu ../../spmv/cucsr.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../spmv/cucsr.cu\" \
	-DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cucoo%.out: hook_main.cu ../../spmv/cucoo.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../spmv/cucoo.cu\" \
	-DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cubsr2-%.out: hook_main.cu ../../spmv/cubsr.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../spmv/cubsr.cu\" \
	-DFP$* -DBB=2 $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cubsr4-%.out: hook_main.cu ../../spmv/cubsr.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../spmv/cubsr.cu\" \
	-DFP$* -DBB=4 $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/gmres.out: hook_main.cu ../../krylov/gmres.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../krylov/gmres.cu\" \
	$(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/f3r%.out: hook_main.cu ../../krylov/f3r.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../krylov/f3r.cu\" \
	-DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/f3rpack.out: hook_main.cu ../../krylov/f3r.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../krylov/f3r.cu\" \
	-DPACK $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/cg.out: hook_main.cu ../../krylov/iocg.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../krylov/iocg.cu\" \
	-DPCG $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/iocg%.out: hook_main.cu ../../krylov/iocg.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../krylov/iocg.cu\" \
	-DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/iocge8my.out: hook_main.cu ../../krylov/iocg.cu | bin
	$(NVCC) -DHOOK_MAIN=\"../../krylov/iocg.cu\" \
	-DPACK $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

PHONY: clean

clean:
	rm bin/*
