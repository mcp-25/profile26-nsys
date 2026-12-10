# System dependent definitions

CC=	nvcc
CFLAGS=	-O3 -g -lineinfo
LFLAGS=

# System independent definitions

MF=	Makefile

EXE=	exe

SRC= \
	boundary.c \
	cfd.c \
	cfdio.c \
	jacobi.c \
	arraymalloc.c

#
# No need to edit below this line
#

.SUFFIXES:
.SUFFIXES: .c .o

OBJ=	$(SRC:.c=.o)

.c.o:
	$(CC) $(CFLAGS) -x cu -c $<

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
