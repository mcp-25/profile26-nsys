CCU ?= 80

CXX= nvcc
CXXFLAGS= -O3 -g -lineinfo -arch=sm_$(CCU)
TARGET= exe

all: $(TARGET)

$(TARGET): main.o mandelbrot.o
	$(CXX) $(CXXFLAGS) -o $@ $^

main.o: main.cpp constants.h mandelbrot.h
	$(CXX) $(CXXFLAGS) -x cu -c $<

mandelbrot.o: mandelbrot.cpp constants.h mandelbrot.h
	$(CXX) $(CXXFLAGS) -x cu -c $<

main.o mandelbrot.o: Makefile

.PHONY: all clean
clean:
	rm -f $(TARGET) *.o *.mod image.pgm core
