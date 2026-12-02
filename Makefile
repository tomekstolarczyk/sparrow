NVCC      ?= nvcc
# -arch=native: kompilujemy pod karte ktora jest w tym komputerze
# -Wall,-Wextra: wszystkie ostrzezenia kompilatora 
NVCCFLAGS := -O3 -std=c++17 -arch=native -lineinfo -Xcompiler -Wall,-Wextra

# cuSPARSE jest czescia CUDA Toolkit, wiec nic nie trzeba doinstalowywac
LDLIBS    := -lcusparse

TARGET := sparrow
SRC    := $(wildcard src/*.cu src/*.cpp)
HDR    := $(wildcard src/*.h)

all: $(TARGET)

# nvcc kompiluje i pliki .cu i zwykle .cpp
$(TARGET): $(SRC) $(HDR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC) $(LDLIBS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
