# Select the correct compiler
#CXX      ?= g++
CXX       = mpic++
CXXFLAGS ?= -std=c++17
CPPFLAGS ?= -O3 -Wall -pedantic -I.
LDLIBS   ?= 
LINK.o := $(LINK.cc) # Use C++ linker.

DEPEND = make.dep

# Define executables
EXEC_SERIAL = main_serial.out
EXEC_PARALLEL = main_parallel.out
EXEC_RCGA_PARALLEL = main_rcga_parallel.out

# Common source files (excluding main files and algorithm implementations)
COMMON_SRCS := $(filter-out main_serial.cpp main_parallel.cpp main_rcga_parallel.cpp pso_serial.cpp pso_mpi.cpp RealCodedGA_parallel.cpp, $(wildcard *.cpp))
COMMON_OBJS = $(COMMON_SRCS:.cpp=.o)

# Source files for serial version
SERIAL_SRCS = $(COMMON_SRCS) main_serial.cpp pso_serial.cpp
SERIAL_OBJS = $(SERIAL_SRCS:.cpp=.o)

# Source files for parallel version  
PARALLEL_SRCS = $(COMMON_SRCS) main_parallel.cpp pso_mpi.cpp
PARALLEL_OBJS = $(PARALLEL_SRCS:.cpp=.o)

# Source files for RCGA parallel version
RCGA_PARALLEL_SRCS = $(COMMON_SRCS) main_rcga_parallel.cpp RealCodedGA_parallel.cpp
RCGA_PARALLEL_OBJS = $(RCGA_PARALLEL_SRCS:.cpp=.o)

# We use a colon after .PHONY. to rename the aliases to avoid clashing with filenames
.PHONY: all build_serial build_parallel build_rcga clean distclean $(DEPEND)

all: $(DEPEND) build_serial build_parallel build_rcga

build_serial: $(EXEC_SERIAL)

build_parallel: $(EXEC_PARALLEL)

build_rcga: $(EXEC_RCGA_PARALLEL)

$(EXEC_SERIAL): $(SERIAL_OBJS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_PARALLEL): $(PARALLEL_OBJS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

$(EXEC_RCGA_PARALLEL): $(RCGA_PARALLEL_OBJS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -o $@ $^ $(LDLIBS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -c -o $@ $<

clean:
	$(RM) $(DEPEND)
	$(RM) *.o

distclean: clean
	$(RM) $(EXEC_SERIAL) $(EXEC_PARALLEL) $(EXEC_RCGA_PARALLEL)
	$(RM) *.csv *.out *.bak *~ run_parameters.json

$(DEPEND): $(wildcard *.cpp)
	@$(RM) $(DEPEND)
	@for file in $(wildcard *.cpp); \
	do \
	  $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MM $${file} >> $(DEPEND); \
	done

-include $(DEPEND)
