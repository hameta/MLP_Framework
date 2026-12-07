#include "act_func.h"



// ActivationFunction

// get_type
std::string ActivationFunction::get_type() {
    return act_func_type;
}



// Sigmoid

// constructor
Sigmoid::Sigmoid() {
    act_func_type = "Sigmoid";
}


// vectorized function
Eigen::VectorXd Sigmoid::vec_func(const Eigen::VectorXd& x) {
    return (1 / (1 + (-x.array()).exp())).matrix();
}


// vectorized derivative
Eigen::VectorXd Sigmoid::vec_drv(const Eigen::VectorXd& x) {
    Eigen::ArrayXd z = (1 / (1 + (-x.array()).exp()));
    return (z * (1 - z)).matrix();
}


// vectorized derivative (with precomputed sigmoid value)
Eigen::VectorXd Sigmoid::vec_drv_from_output(const Eigen::VectorXd& x) {
    return (x.array() * (1 - x.array())).matrix();
}



// ReLU

// constructor
ReLU::ReLU() {
    act_func_type = "ReLU";
}


// vectorized function
Eigen::VectorXd ReLU::vec_func(const Eigen::VectorXd& x) {
    return (x.array().max(0)).matrix();
}


// vectorized derivative
Eigen::VectorXd ReLU::vec_drv(const Eigen::VectorXd& x) {
    return ((x.array() > 0).cast<double>()).matrix();
}



// Tanh

// constructor
Tanh::Tanh() {
    act_func_type = "Tanh";
}


// vectorized function
Eigen::VectorXd Tanh::vec_func(const Eigen::VectorXd& x) {
    return x.array().tanh().matrix();
}


// vectorized derivative
Eigen::VectorXd Tanh::vec_drv(const Eigen::VectorXd& x) {
    return (1 - x.array().tanh().square()).matrix();
}


// vectorized derivative (with precomputed tanh value)
Eigen::VectorXd Tanh::vec_drv_from_output(const Eigen::VectorXd& x) {
    return (1 - x.array().square()).matrix();
}
