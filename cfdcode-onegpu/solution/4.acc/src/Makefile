# System dependent definitions (CCU is exported by modules.sh)

CCU ?= 80

CC=	nvcc
CFLAGS=	-O3 -g -lineinfo -arch=sm_$(CCU)
LFLAGS=

# System independent definitions

MF=	Makefile

EXE=	exe

SRC= \
	boundary.c \
	cfd.c \
	cfdio.c \
	jacobi.c \
	jacobi_cuda.cu \
	arraymalloc.c

#
# No need to edit below this line
#

.SUFFIXES:
.SUFFIXES: .c .o

OBJ=	$(patsubst %.cu,%.o,$(SRC:.c=.o))

.c.o:
	$(CC) $(CFLAGS) -x cu -c $<

%.o: %.cu jacobi.h
	$(CC) $(CFLAGS) -c $<

all:	$(EXE)

$(EXE): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LFLAGS)

$(OBJ):	$(MF)

cfd.o:	boundary.o jacobi.o cfdio.o arraymalloc.o jacobi.h

jacobi.o: jacobi.h

tar:
	tar cvf cfd.tar $(MF) $(INC) $(SRC)

clean:
	rm -f $(OBJ) $(EXE) velocity.dat colourmap.dat cfd.plt core
