#include "layers.h"
#include "optimizer.h"
// #include "loss_func.h"



// NodeLayer

// constructor
NodeLayer::NodeLayer(uint n_nodes_) : n_nodes(n_nodes_), nodes(n_nodes_) {
    // nodes = Eigen::VectorXd(n_nodes_);
}


// get nodes
const Eigen::VectorXd& NodeLayer::get_nodes() {
    return nodes;
}


// set_nodes
void NodeLayer::set_nodes(const Eigen::VectorXd& new_nodes) {
    nodes = new_nodes;
}


// get_node_count
uint NodeLayer::get_node_count() {
    return n_nodes;
}



// DenseLayer

// constructor
DenseLayer::DenseLayer(
    uint n_nodes_,
    uint n_in,
    std::shared_ptr<ActivationFunction> act_func_,
    std::shared_ptr<WeightInit> w_init,
    std::shared_ptr<BiasInit> b_init
) : NodeLayer(n_nodes_) {
    act_func = act_func_;

    // initialize the weights
    weights = w_init->init(n_in, n_nodes_);

    // initialize the biases
    biases = b_init->init(n_nodes_);
}


// get_buffer
const Eigen::VectorXd& DenseLayer::get_buffer() {
    return buffer;
}


// get_weights
const Eigen::MatrixXd& DenseLayer::get_weights() {
    return weights;
}


// get_biases
const Eigen::VectorXd& DenseLayer::get_biases() {
    return biases;
}


// get_act_func
std::shared_ptr<ActivationFunction> DenseLayer::get_act_func() {
    return act_func;
}


// forward_pass
void DenseLayer::forward_pass(const Eigen::VectorXd& input) {
    buffer = weights * input + biases;

    // update the nodes
    nodes = act_func->vec_func(buffer);
}


// backward_pass for hidden layers
Eigen::VectorXd DenseLayer::backward_pass(
    const Eigen::VectorXd& curr_layer_dL_da,
    const Eigen::VectorXd& prev_layer_nodes,
    std::shared_ptr<Optimizer> opt,
    int layer_index
) {

    // Evaluate activation derivative on forward-pass z (stored in buffer)
    Eigen::VectorXd delta = (curr_layer_dL_da.array() * act_func->vec_drv(buffer).array()).matrix();

    // Accumulate gradients in optimizer
    opt->update_grad(delta, delta * prev_layer_nodes.transpose(), layer_index - 1);

    // Return dL/da for previous layer
    return weights.transpose() * delta;
}


// backward_pass for output layer
Eigen::VectorXd DenseLayer::backward_pass(
    const Eigen::VectorXd& label,
    const Eigen::VectorXd& prev_layer_nodes,
    std::shared_ptr<LossFunction> loss_func,
    std::shared_ptr<Optimizer> opt,
    int layer_index
) {
    Eigen::VectorXd delta;

    // Optimized pathway for Sigmoid
    if (act_func->get_type() == "Sigmoid") {

        // Optimized pathway for BinaryCrossEntropy + Sigmoid
        if (loss_func->get_type() == "BinaryCrossEntropy") {
            delta = std::dynamic_pointer_cast<BinaryCrossEntropy>(loss_func)->vec_drv_from_sigmoid(nodes, label);
        }
        // General Sigmoid with other loss functions
        else {
            Eigen::VectorXd d_act = std::dynamic_pointer_cast<Sigmoid>(act_func)->vec_drv_from_output(nodes);
            delta = (loss_func->vec_drv(nodes, label).array() * d_act.array()).matrix();
        }
    }
    // Standard pathway for all other activations (e.g. ReLU, Tanh)
    else {
        delta = (loss_func->vec_drv(nodes, label).array() * act_func->vec_drv(buffer).array()).matrix();
    }
    
    // Accumulate gradients in optimizer
    opt->update_grad(delta, delta * prev_layer_nodes.transpose(), layer_index - 1);

    // Return dL/da for previous layer
    return weights.transpose() * delta;
}


// update_parameters
void DenseLayer::update_parameters(const Eigen::VectorXd& b_grad_, const Eigen::MatrixXd& w_grad_, double lr) {

    // Basic safety check: ensure gradients are initialized and dimensions match
    if (w_grad_.rows() != weights.rows() || w_grad_.cols() != weights.cols()) {
        throw std::runtime_error("Weight gradient dimensions do not match layer weight dimensions.");
    }
    if (b_grad_.size() != biases.size()) {
        throw std::runtime_error("Bias gradient dimension does not match layer bias dimension.");
    }

    // update the weights
    weights -= w_grad_ * lr;

    // update the biases
    biases -= b_grad_ * lr;
}
