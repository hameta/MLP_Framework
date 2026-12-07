#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>



// LearningRateScheduler
class LearningRateScheduler {
    protected:

    // attributes
    double start_lr;


    public:

    // methods

    // destructor
    virtual ~LearningRateScheduler() = default;


    // get_lr
    virtual double get_lr(unsigned int t) = 0;
};



// StepDecay
class StepDecay : public LearningRateScheduler {
    private:

    // attributes
    double decay_factor;
    double step_size;
    

    public:

    // methods

    // constructor
    StepDecay(double start_lr_, double decay_factor_, double step_size_);


    // reset
    void reset(double start_lr_, double decay_factor_, double step_size_);


    // get_lr
    double get_lr(unsigned int t);
};



// ExponentialDecay
class ExponentialDecay : public LearningRateScheduler {
    private:

    // attributes
    double decay_coefficient;
    

    public:

    // methods

    // constructor
    ExponentialDecay(double start_lr_, double decay_coefficient_);


    // reset
    void reset(double start_lr_, double decay_coefficient_);


    // get_lr
    double get_lr(unsigned int t);
};
