# Select the correct compiler
CXX_SERIAL      ?= g++
CXX_PARALLEL    ?= mpic++
CXXFLAGS ?= -std=c++17
CPPFLAGS ?= -O3 -Wall -pedantic -I. -I/usr/include/eigen3
LDLIBS   ?= -llapacke -lopenblas
LINK.o := $(LINK.cc) # Use C++ linker.

DEPEND = make.dep

# Define executables
EXEC_SERIAL = main_pso_serial.out
EXEC_PARALLEL = main_pso_parallel.out
EXEC_RCGA_PARALLEL = main_rcga_parallel.out
EXEC_RCGA_SERIAL = main_rcga_serial.out
EXEC_CMAES_SERIAL = main_cmaes_serial.out
EXEC_CMAES_PARALLEL = main_cmaes_parallel.out

# Common source files (excluding main files and algorithm implementations)
COMMON_SRCS := $(filter-out main_pso_serial.cpp main_pso_parallel.cpp main_rcga_parallel.cpp main_rcga_serial.cpp main_cmaes_serial.cpp main_cmaes_parallel.cpp pso_serial.cpp pso_mpi.cpp RealCodedGA_parallel.cpp RealCodedGA_serial.cpp cmaes_serial.cpp cmaes_mpi_1.cpp cmaes_mpi_2.cpp, $(wildcard *.cpp))
COMMON_OBJS = $(COMMON_SRCS:.cpp=.o)

# Source files for serial version
SERIAL_SRCS = $(COMMON_SRCS) main_pso_serial.cpp pso_serial.cpp
SERIAL_OBJS = $(SERIAL_SRCS:.cpp=.o)

# Source files for parallel version  
PARALLEL_SRCS = $(COMMON_SRCS) main_pso_parallel.cpp pso_mpi.cpp
PARALLEL_OBJS = $(PARALLEL_SRCS:.cpp=.o)

# Source files for RCGA parallel version
RCGA_PARALLEL_SRCS = $(COMMON_SRCS) main_rcga_parallel.cpp RealCodedGA_parallel.cpp
RCGA_PARALLEL_OBJS = $(RCGA_PARALLEL_SRCS:.cpp=.o)

# Source files for RCGA serial version
RCGA_SERIAL_SRCS = $(COMMON_SRCS) main_rcga_serial.cpp RealCodedGA_serial.cpp
RCGA_SERIAL_OBJS = $(RCGA_SERIAL_SRCS:.cpp=.o)

# Source files for CMAES serial version
CMAES_SERIAL_SRCS = $(COMMON_SRCS) main_cmaes_serial.cpp cmaes_serial.cpp
CMAES_SERIAL_OBJS = $(CMAES_SERIAL_SRCS:.cpp=.o)

# Source files for CMAES parallel version
CMAES_PARALLEL_SRCS = $(COMMON_SRCS) main_cmaes_parallel.cpp cmaes_mpi_1.cpp
CMAES_PARALLEL_OBJS = $(CMAES_PARALLEL_SRCS:.cpp=.o)


# We use a colon after .PHONY. to rename the aliases to avoid clashing with filenames
.PHONY: all build_serial build_parallel build_rcga build_rcga_serial build_cmaes_serial build_cmaes_parallel build clean distclean $(DEPEND) setup_python run_plots

all: $(DEPEND) build_serial build_parallel build_rcga build_rcga_serial build_cmaes_serial build_cmaes_parallel 

build_serial: $(EXEC_SERIAL)

build_parallel: $(EXEC_PARALLEL)

build_rcga: $(EXEC_RCGA_PARALLEL)

build_rcga_serial: $(EXEC_RCGA_SERIAL)

build_cmaes_serial: $(EXEC_CMAES_SERIAL)

build_cmaes_parallel: $(EXEC_CMAES_PARALLEL)

$(EXEC_SERIAL): $(SERIAL_OBJS)
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_PARALLEL): $(PARALLEL_OBJS)
	$(CXX_PARALLEL) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_RCGA_PARALLEL): $(RCGA_PARALLEL_OBJS)
	$(CXX_PARALLEL) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_RCGA_SERIAL): $(RCGA_SERIAL_OBJS)
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_CMAES_SERIAL): $(CMAES_SERIAL_OBJS)
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_CMAES_PARALLEL): $(CMAES_PARALLEL_OBJS)
	$(CXX_PARALLEL) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

%.o: %.cpp
	$(CXX_SERIAL) $(CXXFLAGS) $(CPPFLAGS) -c -o $@ $< 

clean:
	$(RM) $(DEPEND)
	$(RM) *.o

distclean: clean
	$(RM) $(EXEC_SERIAL) $(EXEC_PARALLEL) $(EXEC_RCGA_PARALLEL) $(EXEC_RCGA_SERIAL) $(EXEC_CMAES_PARALLEL) $(EXEC_CMAES_SERIAL)
	$(RM) *.csv *.out *.bak *~ run_parameters.json

$(DEPEND): $(wildcard *.cpp)
	@$(RM) $(DEPEND)
	@for file in $(wildcard *.cpp); \
	do \
	  $(CXX_SERIAL) $(CPPFLAGS) $(CXXFLAGS) -MM $${file} >> $(DEPEND); \
	done

-include $(DEPEND)

# --- Python Environment Setup ---
VENV := venv
PYTHON := $(VENV)/bin/python3
PIP := $(VENV)/bin/pip

# Target to set up the Python environment, runs only if venv is not set up
setup_python: $(VENV)/touchfile

$(VENV)/touchfile:
	@echo "Setting up Python virtual environment..."
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install numpy pandas matplotlib seaborn
	touch $(VENV)/touchfile

# Target to run plots
run_plots: setup_python
	@echo "Running plots..."
	$(PYTHON) plots.py