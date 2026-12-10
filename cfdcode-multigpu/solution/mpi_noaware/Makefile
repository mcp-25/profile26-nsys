ifneq ($(MAKECMDGOALS),clean)
ifeq ($(CCU),)
$(error CCU is unset: source ../../modules.sh before make)
endif
endif

# Set the target system
# Can use one of this list: archer, cirrus or linux

NVCC ?= nvcc
MPICC ?= mpicc
CFLAGS = -O3 -arch=sm_$(CCU)
MPI_CFLAGS = $(addprefix -I,$(shell $(MPICC) --showme:incdirs)) -Xcompiler=-pthread
LFLAGS = $(addprefix -L,$(shell $(MPICC) --showme:libdirs)) \
	 $(addprefix -l,$(shell $(MPICC) --showme:libs)) -Xcompiler=-pthread -lm

# System independent definitions

MF=	Makefile

EXE=	cfd

INC= \
	arraymalloc.h \
	boundary.h \
	cfdio.h \
	jacobi.h

SRC= \
	arraymalloc.c \
	boundary.c \
	cfd.c \
	cfdio.c \
	jacobi.c

OUT= \
	velocity.dat \
	colourmap.dat \
	cfd.plt

#
# No need to edit below this line
#

.SUFFIXES:
.SUFFIXES: .c .o

OBJ=	$(SRC:.c=.o)

.c.o:
	$(NVCC) $(CFLAGS) $(MPI_CFLAGS) -x cu -c $<

all:	$(EXE)

$(OBJ):	$(INC)

$(EXE):	$(OBJ)
	$(NVCC) $(CFLAGS) -o $@ $(OBJ) $(LFLAGS)

$(OBJ):	$(MF)

tar:
	tar cvf cfd.tar $(MF) $(INC) $(SRC)

clean:
	rm -f $(OBJ) $(EXE) $(OUT) core 
