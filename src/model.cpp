#include "model.h"
#include <iostream>
#include "loss_func.h"
#include "optimizer.h"
#include "layers.h"
#include "act_func.h"
#include "fstream"




// Model

// constructor
Model::Model(uint n_nodes_in_input_layer) {
    if (n_nodes_in_input_layer == 0) {
        throw std::invalid_argument("Model: the input layer must have at least 1 node.");
    }
    
    // initialize the input layer
    // NodeLayer input_layer(n_nodes_in_input_layer);
 
    // push the input layer back in layers vector
    layers.push_back(std::make_shared<NodeLayer>(n_nodes_in_input_layer));
}



Model::Model(std::string file_path) {

    // access the file
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Model::load: could not open file '" + file_path + "' for reading.");
    }
    
    // read the metadata
    char magic[4];
    file.read(magic, 4);
    if (!file || magic[0] != 'M' || magic[1] != 'L' || magic[2] != 'P' || magic[3] != 'F') {
        throw std::runtime_error("Model::load: '" + file_path + "' is not a valid model file.");
    }
    
    std::uint32_t version;
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (!file || version != 1) {
        throw std::runtime_error("Model::load: unsupported model file version in '" + file_path + "'.");
    }

    // validating the the layer count
    std::uint32_t n_layers;
    file.read(reinterpret_cast<char*>(&n_layers), sizeof(n_layers));
    if (!file || n_layers == 0) {
        throw std::runtime_error("Model::load: corrupted layer count in '" + file_path + "'.");
    }

    // validating the model structure
    std::vector<std::uint32_t> structure(n_layers);
    file.read(reinterpret_cast<char*>(structure.data()), sizeof(std::uint32_t) * n_layers);
    if (!file) {
        throw std::runtime_error("Model::load: corrupted structure in '" + file_path + "'.");
    }
    
    // initializing the input layer
    layers.push_back(std::make_shared<NodeLayer>(structure[0]));
    
    // initializing the non-input layers
    for (std::uint32_t i = 1; i < n_layers; i++) {
        std::uint32_t act_len;
        file.read(reinterpret_cast<char*>(&act_len), sizeof(act_len));
        if (!file || act_len > 256) {
            throw std::runtime_error("Model::load: corrupted activation data in '" + file_path + "'.");
        }
 
        std::string act_type(act_len, '\0');
        file.read(&act_type[0], act_len);
        
        // setting the activation function
        std::shared_ptr<ActivationFunction> act_func_;
        if (act_type == "Sigmoid") {
            act_func_ = sigmoid;
        }
        else if (act_type == "ReLU") {
            act_func_ = relu;
        }
        else if (act_type == "Tanh") {
            act_func_ = tanh_act;
        }

        // invalid activation function error
        else {
            throw std::runtime_error("Model::load: unknown activation function '" + act_type + "' in '" + file_path + "'.");
        }
        
        // setting the parameters
        Eigen::MatrixXd w(structure[i], structure[i - 1]);
        Eigen::VectorXd b(structure[i]);
        file.read(reinterpret_cast<char*>(w.data()), sizeof(double) * w.size());
        file.read(reinterpret_cast<char*>(b.data()), sizeof(double) * b.size());
        if (!file) {
            throw std::runtime_error("Model::load: unexpected end of file in '" + file_path + "'.");
        }
        
        add_layer(structure[i], act_func_, std::make_shared<PresetWeightInit>(w), std::make_shared<PresetBiasInit>(b));
    }

    // end-of-file check
    file.peek();
    if (!file.eof()) {
        throw std::runtime_error("Model::load: unexpected trailing data in '" + file_path + "'.");
    }
}


// add_layer
void Model::add_layer(uint n_nodes_, std::shared_ptr<ActivationFunction> act_func_, std::shared_ptr<WeightInit> w_init, std::shared_ptr<BiasInit> b_init) {

    // validate the layer initialization components
    if (n_nodes_ == 0) {
        throw std::invalid_argument("Model::add_layer: a layer must have at least 1 node.");
    }
    if (!act_func_) {
        throw std::invalid_argument("Model::add_layer: act_func must not be None.");
    }
    if (!w_init) {
        throw std::invalid_argument("Model::add_layer: w_init must not be None.");
    }
    if (!b_init) {
        throw std::invalid_argument("Model::add_layer: b_init must not be None.");
    }
 
    // get the number of nodes in the previous layer
    uint n_in = layers[layers.size() - 1]->get_node_count();
 
    // initialize new DenseLayer pointer
    std::shared_ptr<DenseLayer> new_layer = std::make_shared<DenseLayer>(n_nodes_, n_in, act_func_, w_init, b_init);
 
    // push it back to layers vector
    layers.push_back(new_layer);
}


// forward_pass
void Model::forward_pass(const Eigen::VectorXd& input) {
    
    // load the input layer
    layers[0]->set_nodes(input);

    // loop over the rest of the layers
    uint n_layers = layers.size();
    for (uint i = 1; i < n_layers; i++) {

        // propagate the activations forward
        std::dynamic_pointer_cast<DenseLayer>(layers[i])->forward_pass((layers[i - 1])->get_nodes());
    }
}


// backward_pass
double Model::backward_pass(
    const Eigen::VectorXd& label,
    std::shared_ptr<LossFunction> loss_func,
    std::shared_ptr<Optimizer> opt
) {
    uint n_layers = layers.size();

    // initialize the gradient of loss w.r.t. activations variable (dL/da)
    Eigen::VectorXd dL_da;

    // call backward_pass for the output layer
    dL_da = std::dynamic_pointer_cast<DenseLayer>(layers[n_layers - 1])->backward_pass(
        label, layers[n_layers - 2]->get_nodes(), loss_func, opt, n_layers - 1
    );

    // complete backpropagation for the rest of the layers
    for (int i = n_layers - 2; i > 0; i--) {
        dL_da = std::dynamic_pointer_cast<DenseLayer>(layers[i])->backward_pass(
            dL_da, 
            layers[i - 1]->get_nodes(),
            opt,
            i
        );
    }

    // return the loss
    return loss_func->aggr_func(layers[n_layers - 1]->get_nodes(), label);
}


// update_parameters
void Model::update_parameters(std::shared_ptr<Optimizer> opt, double lr) {

    // get update gradients for biases and weights
    const std::vector<Eigen::VectorXd>& b_grad = opt->get_bias_grad();
    const std::vector<Eigen::MatrixXd>& w_grad = opt->get_weight_grad();

    // loop through the layers
    uint n_layers = layers.size();
    for (uint i = 1; i < n_layers; i++) {
        std::dynamic_pointer_cast<DenseLayer>(layers[i])->update_parameters(
            b_grad[i - 1],
            w_grad[i - 1],
            lr
        );
    }
}


// predict
Eigen::VectorXd Model::predict(const Eigen::VectorXd& input) {
    forward_pass(input);
    return layers.back()->get_nodes();
}


// save
void Model::save(std::string file_path) {

    // create the file
    std::ofstream file(file_path, std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        throw std::runtime_error("Model::save: could not open file '" + file_path + "' for writing.");
    }

    // define the file metadata
    const char magic[4] = {'M', 'L', 'P', 'F'};
    file.write(magic, 4);
    std::uint32_t version = 1;
    file.write(reinterpret_cast<const char*>(&version), sizeof(version));
    
    // write the model's structure
    std::uint32_t n_layers = static_cast<std::uint32_t>(layers.size());
    file.write(reinterpret_cast<const char*>(&n_layers), sizeof(n_layers));
    
    for (const auto& layer : layers) {
        std::uint32_t n_nodes_ = static_cast<std::uint32_t>(layer->get_node_count());
        file.write(reinterpret_cast<const char*>(&n_nodes_), sizeof(n_nodes_));
    }
    
    // loop through the layers
    for (uint i = 1; i < layers.size(); i++) {
        std::shared_ptr<DenseLayer> dense = std::dynamic_pointer_cast<DenseLayer>(layers[i]);
        
        // write the activation function type
        std::string act_type = dense->get_act_func()->get_type();
        std::uint32_t act_len = static_cast<std::uint32_t>(act_type.size());
        file.write(reinterpret_cast<const char*>(&act_len), sizeof(act_len));
        file.write(act_type.data(), act_len);
        
        // write the parameters
        const Eigen::MatrixXd& w = dense->get_weights();
        const Eigen::VectorXd& b = dense->get_biases();
        file.write(reinterpret_cast<const char*>(w.data()), sizeof(double) * w.size());
        file.write(reinterpret_cast<const char*>(b.data()), sizeof(double) * b.size());
    }
    
    // output a report in case of an error
    if (!file.good()) {
        throw std::runtime_error("Model::save: failed while writing to '" + file_path + "'.");
    }
}


// get_layer
std::shared_ptr<NodeLayer> Model::get_layer(uint layer_index) const {
    if (layer_index >= layers.size()) {
        throw std::out_of_range("Model::get_layer: layer_index " + std::to_string(layer_index) + " is out of range for a model with " + std::to_string(layers.size()) + " layers.");
    }
    return layers[layer_index];
}


// get_structure
std::vector<uint> Model::get_structure() const {
    std::vector<uint> structure;
    structure.reserve(layers.size());
    for (const auto& layer : layers) {
        structure.push_back(layer->get_node_count());
    }
    return structure;
}


// validate_dataset
void Model::validate_dataset(Dataset& dset) const {

    // set the target dimenasions
    uint n_in = layers.front()->get_node_count();
    uint n_out = layers.back()->get_node_count();
    
    // initialize report message
    std::ostringstream report;
    uint n_mismatches = 0;

    // loop through the train datapoints
    for (uint point = 0; point < dset.n_train_points; point++) {
        Eigen::Index sample_size = dset.get_train_sample(point).size();
        Eigen::Index label_size = dset.get_train_label(point).size();
        
        // check if the dimensions match the model's structure
        if (sample_size != static_cast<Eigen::Index>(n_in)) {
            report << "\n    train sample " << dset.get_train_index(point) << ": size " << sample_size << ", expected " << n_in << " (input layer)";
            n_mismatches++;
        }
        if (label_size != static_cast<Eigen::Index>(n_out)) {
            report << "\n    train label " << dset.get_train_index(point) << ": size " << label_size << ", expected " << n_out << " (output layer)";
            n_mismatches++;
        }
    }
    
    // loop through the test datapoints
    for (uint point = 0; point < dset.n_test_points; point++) {
        Eigen::Index sample_size = dset.get_test_sample(point).size();
        Eigen::Index label_size = dset.get_test_label(point).size();
        
        // check if the dimensions match the model's structure
        if (sample_size != static_cast<Eigen::Index>(n_in)) {
            report << "\n    test sample " << dset.get_test_index(point) << ": size " << sample_size << ", expected " << n_in << " (input layer)";
            n_mismatches++;
        }
        if (label_size != static_cast<Eigen::Index>(n_out)) {
            report << "\n    test label " << dset.get_test_index(point) << ": size " << label_size << ", expected " << n_out << " (output layer)";
            n_mismatches++;
        }
    }

    // output the report message
    if (n_mismatches != 0) {
        throw std::invalid_argument("Model::verify_dataset: " + std::to_string(n_mismatches) + " dimension mismatch(es) found:" + report.str());
    }
    std::cout << "[+] The dataset is valid [+]\n";
}
