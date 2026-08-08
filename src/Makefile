# ---------------------------
# Generic Makefile (Option A)
# ---------------------------

# Compilers
CXX_SERIAL   := g++
CXX_PARALLEL := mpic++

# Use a single compiler variable for compilation rules (overridden per-target)
CXX ?= $(CXX_SERIAL)

CXXFLAGS  ?= -std=c++17
CPPFLAGS  ?= -O3 -Wall -pedantic -I/usr/include/eigen3
LDFLAGS += -L/usr/lib/x86_64-linux-gnu
LDLIBS    ?= -l:libscalapack-openmpi.so.2.2.1 -llapacke -llapack -lopenblas -lgfortran -lm
LINK.o    := $(LINK.cc) # Use C++ linker.

DEPEND = make.dep

# Executables
EXEC_SERIAL         = main_pso_serial.out
EXEC_PARALLEL       = main_pso_parallel.out
EXEC_RCGA_PARALLEL  = main_rcga_parallel.out
EXEC_RCGA_SERIAL    = main_rcga_serial.out
EXEC_CMAES_SERIAL   = main_cmaes_serial.out
EXEC_CMAES_PARALLEL = main_cmaes_parallel.out
EXEC_DE_SERIAL      = main_de_serial.out
EXEC_DE_PARALLEL    = main_de_parallel.out

# Common source files (excluding mains and algorithm implementations)
# TODO: functions.cpp is also directly included in main_*.cpp; compiling it as a
# separate translation unit can lead to ODR issues. Consider turning it into a
# header or removing it from the compiled sources.
COMMON_SRCS := $(filter-out \
	main_pso_serial.cpp main_pso_parallel.cpp \
	main_rcga_parallel.cpp main_rcga_serial.cpp \
	main_cmaes_serial.cpp main_cmaes_parallel.cpp \
	main_de_serial.cpp main_de_parallel.cpp \
	pso_serial.cpp pso_mpi.cpp \
	RealCodedGA_parallel.cpp RealCodedGA_serial.cpp \
	cmaes_serial.cpp cmaes_mpi.cpp \
	de_serial.cpp de_parallel.cpp, \
	$(wildcard *.cpp))

# PSO serial
SERIAL_SRCS = $(COMMON_SRCS) main_pso_serial.cpp pso_serial.cpp
SERIAL_OBJS = $(SERIAL_SRCS:.cpp=.o)

# PSO parallel
PARALLEL_SRCS = $(COMMON_SRCS) main_pso_parallel.cpp pso_mpi.cpp
PARALLEL_OBJS = $(PARALLEL_SRCS:.cpp=.o)

# RCGA parallel
RCGA_PARALLEL_SRCS = $(COMMON_SRCS) main_rcga_parallel.cpp RealCodedGA_parallel.cpp
RCGA_PARALLEL_OBJS = $(RCGA_PARALLEL_SRCS:.cpp=.o)

# RCGA serial
RCGA_SERIAL_SRCS = $(COMMON_SRCS) main_rcga_serial.cpp RealCodedGA_serial.cpp
RCGA_SERIAL_OBJS = $(RCGA_SERIAL_SRCS:.cpp=.o)

# CMAES serial
CMAES_SERIAL_SRCS = $(COMMON_SRCS) main_cmaes_serial.cpp cmaes_serial.cpp
CMAES_SERIAL_OBJS = $(CMAES_SERIAL_SRCS:.cpp=.o)

# CMAES parallel
CMAES_PARALLEL_SRCS = $(COMMON_SRCS) main_cmaes_parallel.cpp cmaes_mpi.cpp
CMAES_PARALLEL_OBJS = $(CMAES_PARALLEL_SRCS:.cpp=.o)

# DE serial
DE_SERIAL_SRCS = $(COMMON_SRCS) main_de_serial.cpp de_serial.cpp
DE_SERIAL_OBJS = $(DE_SERIAL_SRCS:.cpp=.o)

# DE parallel
DE_PARALLEL_SRCS = $(COMMON_SRCS) main_de_parallel.cpp de_parallel.cpp
DE_PARALLEL_OBJS = $(DE_PARALLEL_SRCS:.cpp=.o)

# Phony targets
.PHONY: all build_serial build_parallel build_rcga build_rcga_serial \
        build_cmaes_serial build_cmaes_parallel build_de_serial build_de_parallel \
        build clean distclean \
        $(DEPEND) setup_python run_plots

all: $(DEPEND) build_serial build_parallel build_rcga build_rcga_serial build_cmaes_serial build_cmaes_parallel build_de_serial build_de_parallel

build_serial: $(EXEC_SERIAL)
build_parallel: $(EXEC_PARALLEL)
build_rcga: $(EXEC_RCGA_PARALLEL)
build_rcga_serial: $(EXEC_RCGA_SERIAL)
build_cmaes_serial: $(EXEC_CMAES_SERIAL)
build_cmaes_parallel: $(EXEC_CMAES_PARALLEL)
build_de_serial: $(EXEC_DE_SERIAL)
build_de_parallel: $(EXEC_DE_PARALLEL)

# --- Link rules ---
$(EXEC_SERIAL): $(SERIAL_OBJS)
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_PARALLEL): $(PARALLEL_OBJS)
	$(CXX_PARALLEL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_RCGA_PARALLEL): $(RCGA_PARALLEL_OBJS)
	$(CXX_PARALLEL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_RCGA_SERIAL): $(RCGA_SERIAL_OBJS)
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_CMAES_SERIAL): $(CMAES_SERIAL_OBJS)
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_CMAES_PARALLEL): $(CMAES_PARALLEL_OBJS)
	$(CXX_PARALLEL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_DE_SERIAL): $(DE_SERIAL_OBJS)
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_DE_PARALLEL): $(DE_PARALLEL_OBJS)
	$(CXX_PARALLEL) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# --- Option A: compile rule uses $(CXX), overridden per-target ---
%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) -c -o $@ $<

# Tell make to use mpic++ for compilation of objects belonging to parallel executables
$(EXEC_PARALLEL):       CXX = $(CXX_PARALLEL)
$(EXEC_RCGA_PARALLEL):  CXX = $(CXX_PARALLEL)
$(EXEC_CMAES_PARALLEL): CXX = $(CXX_PARALLEL)
$(EXEC_DE_PARALLEL):    CXX = $(CXX_PARALLEL)

# Cleanup
clean:
	$(RM) $(DEPEND)
	$(RM) *.o

distclean: clean
	$(RM) $(EXEC_SERIAL) $(EXEC_PARALLEL) $(EXEC_RCGA_PARALLEL) $(EXEC_RCGA_SERIAL) $(EXEC_CMAES_PARALLEL) $(EXEC_CMAES_SERIAL) $(EXEC_DE_SERIAL) $(EXEC_DE_PARALLEL)
	$(RM) *.csv *.out *.bak *~ run_parameters.json

# Dependencies (still generic; uses serial compiler)
$(DEPEND): $(wildcard *.cpp)
	@$(RM) $(DEPEND)
	@for file in $(wildcard *.cpp); do \
	  $(CXX_SERIAL) $(CPPFLAGS) $(LDFLAGS) $(CXXFLAGS) -MM $${file} >> $(DEPEND); \
	done

-include $(DEPEND)

# --- Python Environment Setup ---
# VENV   := venv
# PYTHON := $(VENV)/bin/python3
# PIP    := $(VENV)/bin/pip

# setup_python: $(VENV)/touchfile

# $(VENV)/touchfile:
# 	@echo "Setting up Python virtual environment..."
#	python3 -m venv $(VENV)
#	$(PIP) install --upgrade pip
#	$(PIP) install numpy pandas matplotlib seaborn
#	touch $(VENV)/touchfile
#
#run_plots: setup_python
#	@echo "Running plots..."
#	$(PYTHON) plots.py
