NVCC      ?= nvcc
NVCCFLAGS := -O3 -std=c++17 -arch=native -lineinfo -Xcompiler -Wall,-Wextra

TARGET := spmv
SRC    := src/main.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

clean:
	rm -f $(TARGET)

.PHONY: all clean