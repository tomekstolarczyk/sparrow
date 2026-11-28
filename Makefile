NVCC      ?= nvcc
NVCCFLAGS := -O3 -std=c++17 -arch=native -lineinfo -Xcompiler -Wall,-Wextra

TARGET := sparrow
SRC    := $(wildcard src/*.cu src/*.cpp)
HDR    := $(wildcard src/*.h)

all: $(TARGET)

# nvcc compiles both .cu and plain .cpp files
$(TARGET): $(SRC) $(HDR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC)

clean:
	rm -f $(TARGET)

.PHONY: all clean
