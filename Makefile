NVCC      ?= nvcc
NVCCFLAGS := -O3 -std=c++17 -arch=native -lineinfo -Xcompiler -Wall,-Wextra

# cuSPARSE is part of the CUDA Toolkit, so linking it needs nothing extra to be installed
LDLIBS    := -lcusparse

TARGET := sparrow
SRC    := $(wildcard src/*.cu src/*.cpp)
HDR    := $(wildcard src/*.h)

all: $(TARGET)

# nvcc compiles both .cu and plain .cpp files
$(TARGET): $(SRC) $(HDR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC) $(LDLIBS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
