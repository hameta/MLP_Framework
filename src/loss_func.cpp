#include "loss_func.h"



// LossFunction

// get_type
std::string LossFunction::get_type() {
    return loss_func_type;
}



// MeanSquaredError

// constructor
MeanSquaredError::MeanSquaredError() {
    loss_func_type = "MeanSquaredError";
}


// vectorized function
Eigen::VectorXd MeanSquaredError::vec_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) {
    return ((pred - label).array().square()).matrix();
}


// vectorized derivative
Eigen::VectorXd MeanSquaredError::vec_drv(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) {
    return 2.0 * (pred - label);
}


// aggregate function
double MeanSquaredError::aggr_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) {
    return ((pred - label).array().square()).mean();
}



// BinaryCrossEntropy

// constructor
BinaryCrossEntropy::BinaryCrossEntropy() {
    loss_func_type = "BinaryCrossEntropy";
}


// vectorized function
Eigen::VectorXd BinaryCrossEntropy::vec_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) {

    // correct the output, so that 0 < pred < 1
    const double eps = 1e-12;
    Eigen::ArrayXd corrected_pred = pred.array().max(eps).min(1-eps);

    // calculate the loss
    return (-label.array() * corrected_pred.log() - (1 - label.array()) * (1 - corrected_pred).log()).matrix();
}


// vectorized derivative
Eigen::VectorXd BinaryCrossEntropy::vec_drv(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) {

    // correct the output, so that 0 < pred < 1
    const double eps = 1e-12;
    Eigen::ArrayXd corrected_pred = pred.array().max(eps).min(1-eps);

    // calculate the derivative
    return ((corrected_pred - label.array()) / (corrected_pred * (1 - corrected_pred))).matrix();
}


// vectorized derivative (from sigmoid output)
Eigen::VectorXd BinaryCrossEntropy::vec_drv_from_sigmoid(const Eigen::VectorXd& output, const Eigen::VectorXd& label) {
    return output - label;
}


// aggregate function
double BinaryCrossEntropy::aggr_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) {
    
    // correct the output, so that 0 < pred < 1
    const double eps = 1e-12;
    Eigen::ArrayXd corrected_pred = pred.array().max(eps).min(1-eps);

    // calculate the loss
    return (-label.array() * corrected_pred.log() - (1 - label.array()) * (1 - corrected_pred).log()).mean();
}
