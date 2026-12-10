CC=     mpicc
CFLAGS= -O3 -g
LFLAGS= -lm

MF=     Makefile
EXE=    cfd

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

.SUFFIXES:
.SUFFIXES: .c .o

OBJ=    $(SRC:.c=.o)

.c.o:
	$(CC) $(CFLAGS) -c $<

all:    $(EXE)

$(OBJ): $(INC)

$(EXE): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LFLAGS)

$(OBJ): $(MF)

.PHONY: all clean
clean:
	rm -f $(OBJ) $(EXE) $(OUT) core 
