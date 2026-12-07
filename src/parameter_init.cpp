#include "parameter_init.h"



// BiasZeroInit

// init
Eigen::VectorXd BiasZeroInit::init(uint n_nodes) {
    return Eigen::VectorXd::Zero(n_nodes);
}



PresetBiasInit::PresetBiasInit(const Eigen::VectorXd& preset_biases_) : preset_biases(preset_biases_) {}
 
 
Eigen::VectorXd PresetBiasInit::init(uint n_nodes) {
    if (preset_biases.size() != static_cast<Eigen::Index>(n_nodes)) {
        throw std::runtime_error("Preset bias dimension does not match the layer node count.");
    }
    return preset_biases;
}



// XavierInit

// init
Eigen::MatrixXd XavierInit::init(uint n_in, uint n_out) {
    
    // determine the upper/lower limit for a single weight using Xavier technique
    double limit = std::sqrt(6.0 / (n_in + n_out));

    // generate a matrix with shape (n_out * n_in) of random numbers within the range [-1, 1]
    // then, return the random matrix scaled by limit
    return Eigen::MatrixXd::Random(n_out, n_in) * limit;
}



// HeInit

// init
Eigen::MatrixXd HeInit::init(uint n_in, uint n_out) {

    // determine the upper/lower limit for a single weight using He technique
    double limit = std::sqrt(6.0 / (n_in));

    // generate a matrix with shape (n_out * n_in) of random numbers within the range [-1, 1]
    // then, return the random matrix scaled by limit
    return Eigen::MatrixXd::Random(n_out, n_in) * limit;
}
 
 
 
PresetWeightInit::PresetWeightInit(const Eigen::MatrixXd& preset_weights_) : preset_weights(preset_weights_) {}
 
 
Eigen::MatrixXd PresetWeightInit::init(uint n_in, uint n_out) {
    if (preset_weights.rows() != static_cast<Eigen::Index>(n_out) || preset_weights.cols() != static_cast<Eigen::Index>(n_in)) {
        throw std::runtime_error("Preset weight dimensions do not match the layer dimensions.");
    }
    return preset_weights;
}
