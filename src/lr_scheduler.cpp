#include "lr_scheduler.h"



// StepDecay

// constructor
StepDecay::StepDecay(double start_lr_, double decay_factor_, double step_size_) {
    reset(start_lr_, decay_factor_, step_size_);
}


// reset
void StepDecay::reset(double start_lr_, double decay_factor_, double step_size_) {

    // validate the parameters
    if (!(start_lr_ > 0.0) || !std::isfinite(start_lr_)) {
        throw std::invalid_argument("StepDecay: start_lr must be a positive number, got " + std::to_string(start_lr_) + ".");
    }
    if (!(decay_factor_ > 0.0 && decay_factor_ <= 1.0)) {
        throw std::invalid_argument("StepDecay: decay_factor must be in the range (0, 1], got " + std::to_string(decay_factor_) + ".");
    }
    if (!(step_size_ > 0.0) || !std::isfinite(step_size_)) {
        throw std::invalid_argument("StepDecay: step_size must be a positive number, got " + std::to_string(step_size_) + ".");
    }

    // reset the parameters
    start_lr = start_lr_;
    decay_factor = decay_factor_;
    step_size = step_size_;
}


// get_lr
double StepDecay::get_lr(unsigned int t) {
    return start_lr * pow(decay_factor, t / step_size);
}



// ExponentialDecay

// constructor
ExponentialDecay::ExponentialDecay(double start_lr_, double decay_coefficient_) {
    reset(start_lr_, decay_coefficient_);
}


// reset
void ExponentialDecay::reset(double start_lr_, double decay_coefficient_) {

    // validate the parameters
    if (!(start_lr_ > 0.0) || !std::isfinite(start_lr_)) {
        throw std::invalid_argument("ExponentialDecay: start_lr must be a positive number, got " + std::to_string(start_lr_) + ".");
    }
    if (!(decay_coefficient_ >= 0.0) || !std::isfinite(decay_coefficient_)) {
        throw std::invalid_argument("ExponentialDecay: decay_coefficient must be zero or positive, got " + std::to_string(decay_coefficient_) + ".");
    }

    // reset the parameters
    start_lr = start_lr_;
    decay_coefficient = decay_coefficient_;
}


// get_lr
double ExponentialDecay::get_lr(unsigned int t) {
    return start_lr * exp(-decay_coefficient * t);
}
