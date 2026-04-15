NVCC  := nvcc
CXX   := g++
FLAGS := -std=c++20 -O3 -arch=sm_80 --extended-lambda --expt-relaxed-constexpr
CXX_FLAGS := -Xcompiler="-std=c++20 -O3 -fopenmp -Wall -Wextra"
INCL  := ../

IOCG := bin/cg.out bin/iocge8my.out \
          bin/iocg64.out bin/iocg32.out bin/iocg16.out
FFFR := bin/gmres.out bin/f3r64.out bin/f3r16.out bin/f3rpack.out

all: $(FFFR) $(IOCG)

bin:
	mkdir -p bin

bin/gmres.out: gmres.cu | bin
	$(NVCC) $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/f3r%.out: f3r.cu | bin
	$(NVCC) -DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/f3rpack.out: f3r.cu | bin
	$(NVCC) -DPACK $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/cg.out: iocg.cu | bin
	$(NVCC) -DPCG $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/iocg%.out: iocg.cu | bin
	$(NVCC) -DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/iocge8my.out: iocg.cu | bin
	$(NVCC) -DPACK $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@
