#pragma once
#include "eigen3/Eigen/Dense"
#include "act_func.h"
#include "parameter_init.h"
#include <memory>

#include "loss_func.h"


// Forward declaration to resolve circular dependency
class Optimizer;
// class LossFunction;


// NodeLayer
class NodeLayer {
    protected:

    // attributes
    uint n_nodes;
    Eigen::VectorXd nodes;


    public:

    // constructor
    NodeLayer(uint n_nodes_);

    // destructor
    virtual ~NodeLayer() = default;


    // get nodes
    const Eigen::VectorXd& get_nodes();


    // set_nodes
    void set_nodes(const Eigen::VectorXd& new_nodes);


    // get_node_count
    uint get_node_count();
};



// DenseLayer
class DenseLayer : public NodeLayer {
    private:

    // attributes
    Eigen::VectorXd buffer;    // buffer for storing preactivation values (weighted sums)
    Eigen::MatrixXd weights;
    Eigen::VectorXd biases;
    std::shared_ptr<ActivationFunction> act_func;


    public:

    // constructor
    DenseLayer(uint n_nodes_, uint n_in, std::shared_ptr<ActivationFunction> act_func_, std::shared_ptr<WeightInit> w_init, std::shared_ptr<BiasInit> b_init);


    // deleting the set_nodes method
    void set_nodes(const Eigen::VectorXd& new_nodes) = delete;


    // get_buffer
    const Eigen::VectorXd& get_buffer();


    // get_weights
    const Eigen::MatrixXd& get_weights();


    // get_biases
    const Eigen::VectorXd& get_biases();


    // get_b_grad
    const Eigen::VectorXd& get_b_grad();


    // get_w_grad
    const Eigen::MatrixXd& get_w_grad();


    std::shared_ptr<ActivationFunction> get_act_func();


    // forward_pass
    void forward_pass(const Eigen::VectorXd& input);


    // backward_pass (taking gradient of loss w.r.t. activations in the current layer, i.e. dL/da)
    Eigen::VectorXd backward_pass(const Eigen::VectorXd& curr_layer_dL_da, const Eigen::VectorXd& prev_layer_nodes, std::shared_ptr<Optimizer> opt, int layer_index);


    // backward_pass (taking the label values; can only be applied to the output layer)
    Eigen::VectorXd backward_pass(const Eigen::VectorXd& label, const Eigen::VectorXd& prev_layer_nodes, std::shared_ptr<LossFunction> loss_func, std::shared_ptr<Optimizer> opt, int layer_index);


    // update_parameters
    void update_parameters(const Eigen::VectorXd& b_grad_, const Eigen::MatrixXd& w_grad_, double lr);
};
