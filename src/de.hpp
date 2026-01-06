#ifndef DE_HPP
#define DE_HPP

#include "interfaces.hpp"
#include "RealCodedGA.hpp" // For Individual struct

OutputObject de_serial(
    const TestFunction& f,
    const StopCriterion& stop,
    int population_size,
    double crossover_rate = 0.9,
    double mutation_factor = 0.5
);

#endif // DE_HPP
