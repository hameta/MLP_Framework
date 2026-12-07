#pragma once
#include <vector>
#include "eigen3/Eigen/Dense"
#include <memory>



// Forward declarations
class ActivationFunction;
class WeightInit;
class BiasInit;
class NodeLayer;
class LossFunction;
class Optimizer;
class Dataset;
 
 
// Model
class Model {
    private:
 
    // attributes
    std::vector<std::shared_ptr<NodeLayer> > layers;
 
 
    public:
 
    // constructor
    Model(uint n_nodes_in_input_layer);
 
 
    Model(std::string file_path);
 
 
    // add_layer
    void add_layer(uint n_nodes_, std::shared_ptr<ActivationFunction> act_func_, std::shared_ptr<WeightInit> w_init, std::shared_ptr<BiasInit> b_init);
 
 
    // forward_pass
    void forward_pass(const Eigen::VectorXd& input);
 
 
    // backward_pass
    double backward_pass(const Eigen::VectorXd& label, std::shared_ptr<LossFunction> loss_func, std::shared_ptr<Optimizer> opt);
 
 
    // update_parameters
    void update_parameters(std::shared_ptr<Optimizer> opt, double lr);
 
 
    // predict
    Eigen::VectorXd predict(const Eigen::VectorXd&);
 
 
    // save
    void save(std::string file_path);
 
    
    // get_layer
    std::shared_ptr<NodeLayer> get_layer(uint layer_index) const;
 
 
    // get_structure
    std::vector<uint> get_structure() const;
 
 
    // validate_dataset
    void validate_dataset(Dataset& dset) const;
};
