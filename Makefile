NVCC ?= nvcc
ARCH ?= sm_89
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH)

HEADERS = $(wildcard src/*h)

all: rocket

rocket: main.o kernels.o es.o verify.o
	$(NVCC) $(NVFLAGS) -o $@ $^

train_cpu: train_cpu.o es.o
	$(NVCC) $(NVFLAGS) -o $@ $^

%.o: src/%.cu $(HEADERS)
	$(NVCC) $(NVFLAGS) -c $< -o $@

%.o: src/%.cpp $(HEADERS)
	$(NVCC) $(NVFLAGS) -x cu -c $< -o $@

check: rocket
	./rocket check

check-bug: rocket
	./rocket check-one 64 1 --inject-bug; test $$? -eq 2

bench: rocket
	./rocket bench

clean:
	rm -f *.o rocket train_cpu

.PHONY: all check check-bug bench clean
