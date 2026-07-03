NVCC  := nvcc
CXX   := g++
FLAGS := -std=c++20 -O3 -arch=sm_80 --extended-lambda --expt-relaxed-constexpr
CXX_FLAGS := -Xcompiler="-std=c++20 -O3 -fopenmp -Wall -Wextra"
INCL  := ../

SUITE_FP16 := bin/pack16.out bin/sell16.out bin/cusell16.out bin/cucsr16.out \
              bin/cucoo16.out bin/cubsr2-16.out bin/cubsr4-16.out
SUITE_FP32 := bin/pack32.out bin/sell32.out bin/cusell32.out bin/cusell1632.out \
              bin/cusellbf1632.out

all: $(SUITE_FP16) $(SUITE_FP32) 

bin:
	mkdir -p bin

bin/pack16.out: pack16.cu | bin
	$(NVCC) $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/pack32.out: pack32.cu | bin
	$(NVCC) $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@

bin/sell%.out: sell.cu | bin
	$(NVCC) -DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cusell%.out: cusell.cu | bin
	$(NVCC) -DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cucsr%.out: cucsr.cu | bin
	$(NVCC) -DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cucoo%.out: cucoo.cu | bin
	$(NVCC) -DFP$* $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cubsr2-%.out: cubsr.cu | bin
	$(NVCC) -DFP$* -DBB=2 $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

bin/cubsr4-%.out: cubsr.cu | bin
	$(NVCC) -DFP$* -DBB=4 $(FLAGS) -ccbin=$(CXX) $(CXX_FLAGS) -I $(INCL) $< -o $@ -lcusparse

PHONY: clean

clean:
	rm bin/*
