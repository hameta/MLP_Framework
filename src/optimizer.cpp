#include <cstdint>
#include "optimizer.h"
#include "model.h"
#include "loss_func.h"
#include <cmath>
#include <stdexcept>
#include <string>



// Optimizer

// destructor
Optimizer::~Optimizer() = default;


// MiniBatchGradientDescent

// constructor
MiniBatchGradientDescent::MiniBatchGradientDescent() : Optimizer() {

}


// bind_model
void MiniBatchGradientDescent::bind_model(Model& mdl_) {
    // call base class binding
    mdl = &mdl_;

    // fetch layer node counts
    std::vector<uint> structure = mdl->get_structure();

    // clear previous gradient buffers
    batch_b_grad.clear();
    batch_w_grad.clear();

    if (structure.size() <= 1) return;

    // resize gradient containers to match TRAINABLE layers (N - 1)
    batch_b_grad.resize(structure.size() - 1);
    batch_w_grad.resize(structure.size() - 1);

    // initialize trainable layer gradients
    for (size_t i = 1; i < structure.size(); i++) {
        uint n_out = structure[i];
        uint n_in = structure[i - 1];

        batch_b_grad[i - 1] = Eigen::VectorXd::Zero(n_out);
        batch_w_grad[i - 1] = Eigen::MatrixXd::Zero(n_out, n_in);
    }
}


// reset_grad
void MiniBatchGradientDescent::reset_grad() {
    
    // loop through the layers
    uint n_layers = batch_b_grad.size();
    for (uint i = 0; i < n_layers; i++) {
        
        // reset the update gradients to zero
        batch_b_grad[i].setZero();
        batch_w_grad[i].setZero();
    }
}


// divide_grad
void MiniBatchGradientDescent::divide_grad(uint batch_size) {

    // loop through the layers
    uint n_layers = batch_b_grad.size();
    for (uint i = 0; i < n_layers; i++) {

        // divide the update gradients by the mini-batch size
        batch_b_grad[i] /= batch_size;
        batch_w_grad[i] /= batch_size;
    }
}


// update_grad
void MiniBatchGradientDescent::update_grad(const Eigen::VectorXd& b_grad, const Eigen::MatrixXd& w_grad, int layer_index) {

    // update bias gradient
    batch_b_grad[layer_index] += b_grad;

    // update weight gradient
    batch_w_grad[layer_index] += w_grad;
}


// get_bias_grad
const std::vector<Eigen::VectorXd>& MiniBatchGradientDescent::get_bias_grad() {
    return batch_b_grad;
}


// get_weight_grad
const std::vector<Eigen::MatrixXd>& MiniBatchGradientDescent::get_weight_grad() {
    return batch_w_grad;
}


// train
void MiniBatchGradientDescent::train(Dataset& dset, uint n_epochs, uint batch_size, std::shared_ptr<LossFunction> loss_func, std::shared_ptr<LearningRateScheduler> lrs) {

    // validate the model pointer
    if (mdl == nullptr) {
        throw std::runtime_error("MiniBatchGradientDescent::train: no model is bound; call bind_model(model) before training.");
    }

    // validate the training configurations
    std::vector<uint> structure = mdl->get_structure();
    if (structure.size() < 2) {
        throw std::runtime_error("MiniBatchGradientDescent::train: the model has no dense layers; add at least one layer with add_layer before training.");
    }
    if (structure.size() - 1 != batch_b_grad.size()) {
        throw std::runtime_error("MiniBatchGradientDescent::train: the model's structure changed after bind_model; call bind_model(model) again.");
    }
    if (n_epochs == 0) {
        throw std::invalid_argument("MiniBatchGradientDescent::train: n_epochs must be at least 1.");
    }
    if (batch_size == 0) {
        throw std::invalid_argument("MiniBatchGradientDescent::train: batch_size must be at least 1.");
    }
    if (!loss_func) {
        throw std::invalid_argument("MiniBatchGradientDescent::train: loss_func must not be None.");
    }
    if (!lrs) {
        throw std::invalid_argument("MiniBatchGradientDescent::train: lrs (learning-rate scheduler) must not be None.");
    }
    if (dset.n_train_points == 0) {
        throw std::invalid_argument("MiniBatchGradientDescent::train: the dataset has no training data; call set_train_data first.");
    }
    if (dset.n_test_points == 0) {
        throw std::invalid_argument("MiniBatchGradientDescent::train: the dataset has no test data; call set_test_data first.");
    }

    // validate dataset
    mdl->validate_dataset(dset);

    // initialize the training step
    uint t = 1;
    
    // declare the training and testing aggregate loss
    double train_loss;
    double test_loss;

    // declare batch_through
    uint batch_through;

    // loop for the number of epochs
    for (uint epoch = 0; epoch < n_epochs; epoch++) {
        
        // reset the update gradients
        reset_grad();

        // set the losses to 0
        train_loss = 0;
        test_loss = 0;

        // reset batch_through
        batch_through = 0;

        // loop through the train dataset
        for (uint point = 0; point < dset.n_train_points; point++) {

            // forward pass
            mdl->forward_pass(dset.get_train_sample(point));

            // backward pass
            train_loss += mdl->backward_pass(dset.get_train_label(point), loss_func, shared_from_this()) / dset.n_train_points;
            batch_through++;
            
            // check if the mini-batch is over
            if (batch_through == batch_size) {

                // divide the gradients by the mini-batch size
                divide_grad(static_cast<double>(batch_size));

                // update the model's parameters and the training step
                mdl->update_parameters(shared_from_this(), lrs->get_lr(t));
                t++;

                // reset the update gradients
                reset_grad();

                // reset batch_through
                batch_through = 0;
            }
        }

        // complete the parameter update (if incomplete)
        if (batch_through != 0) {
            divide_grad(static_cast<double>(batch_through));
            mdl->update_parameters(shared_from_this(), lrs->get_lr(t));
            t++;
        }

        // loop through the test dataset
        for (uint point = 0; point < dset.n_test_points; point++) {

            // predict and evaluate the loss
            test_loss += loss_func->aggr_func(mdl->predict(dset.get_test_sample(point)), dset.get_test_label(point));      
        }

        // normalizing the test loss
        test_loss /= dset.n_test_points;

        // output the epoch report
        std::cout << "Epoch " << epoch << ":\n    train_loss = " << train_loss << "\n    test_loss = " << test_loss << "\n";
    }   
}



// Adam

// constructor
Adam::Adam(double beta1_, double beta2_, double epsilon_) : Optimizer() {
    configure(beta1_, beta2_, epsilon_);
}
 
 
void Adam::configure(double beta1_, double beta2_, double epsilon_) {

    // validate the hyperparameters
    if (!(beta1_ >= 0.0 && beta1_ < 1.0)) {
        throw std::invalid_argument("Adam: beta1 must be in the range [0, 1), got " + std::to_string(beta1_) + ".");
    }
    if (!(beta2_ >= 0.0 && beta2_ < 1.0)) {
        throw std::invalid_argument("Adam: beta2 must be in the range [0, 1), got " + std::to_string(beta2_) + ".");
    }
    if (!(epsilon_ > 0.0) || !std::isfinite(epsilon_)) {
        throw std::invalid_argument("Adam: epsilon must be a positive number, got " + std::to_string(epsilon_) + ".");
    }
    
    // set the hyperparameters
    beta1 = beta1_;
    beta2 = beta2_;
    epsilon = epsilon_;
 
    reset_moments();
}
 

// get_beta1
double Adam::get_beta1() {
    return beta1;
}
 

// get_beta2
double Adam::get_beta2() {
    return beta2;
}
 
 
// get_epsilon
double Adam::get_epsilon() {
    return epsilon;
}
 
 
// bind_model
void Adam::bind_model(Model& mdl_) {
    mdl = &mdl_;
 
    // get model structure
    std::vector<uint> structure = mdl->get_structure();
    
    // clear the buffers
    batch_b_grad.clear();
    batch_w_grad.clear();
    m_b.clear();
    m_w.clear();
    v_b.clear();
    v_w.clear();
    step_b.clear();
    step_w.clear();
    
    // set the training step to 0
    adam_t = 0;
    
    // check structure
    if (structure.size() <= 1) return;
 
    size_t n_trainable = structure.size() - 1;
    
    // resize the buffers to match the model structure
    batch_b_grad.resize(n_trainable);
    batch_w_grad.resize(n_trainable);
    m_b.resize(n_trainable);
    m_w.resize(n_trainable);
    v_b.resize(n_trainable);
    v_w.resize(n_trainable);
    step_b.resize(n_trainable);
    step_w.resize(n_trainable);
    
    // 
    for (size_t i = 1; i < structure.size(); i++) {
        uint n_out = structure[i];
        uint n_in = structure[i - 1];
 
        batch_b_grad[i - 1] = Eigen::VectorXd::Zero(n_out);
        batch_w_grad[i - 1] = Eigen::MatrixXd::Zero(n_out, n_in);
        m_b[i - 1] = Eigen::VectorXd::Zero(n_out);
        m_w[i - 1] = Eigen::MatrixXd::Zero(n_out, n_in);
        v_b[i - 1] = Eigen::VectorXd::Zero(n_out);
        v_w[i - 1] = Eigen::MatrixXd::Zero(n_out, n_in);
        step_b[i - 1] = Eigen::VectorXd::Zero(n_out);
        step_w[i - 1] = Eigen::MatrixXd::Zero(n_out, n_in);
    }
}
 
 
// reset_grad
void Adam::reset_grad() {
    uint n_layers = batch_b_grad.size();
    for (uint i = 0; i < n_layers; i++) {
        batch_b_grad[i].setZero();
        batch_w_grad[i].setZero();
    }
}
 
 
// divide_grad
void Adam::divide_grad(uint batch_size) {
    uint n_layers = batch_b_grad.size();
    for (uint i = 0; i < n_layers; i++) {
        batch_b_grad[i] /= batch_size;
        batch_w_grad[i] /= batch_size;
    }
}
 

// reset_moments
void Adam::reset_moments() {
    adam_t = 0;
 
    uint n_layers = m_b.size();
    for (uint i = 0; i < n_layers; i++) {
        m_b[i].setZero();
        m_w[i].setZero();
        v_b[i].setZero();
        v_w[i].setZero();
        step_b[i].setZero();
        step_w[i].setZero();
    }
}
 
 
// compute_step
void Adam::compute_step() {
    adam_t++;
    
    // set up the bias correction
    double bias_corr1 = 1.0 - std::pow(beta1, static_cast<double>(adam_t));
    double bias_corr2 = 1.0 - std::pow(beta2, static_cast<double>(adam_t));
    
    uint n_layers = batch_b_grad.size();
    for (uint i = 0; i < n_layers; i++) {

        // m-buffer direction
        m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * batch_b_grad[i];
        m_w[i] = beta1 * m_w[i] + (1.0 - beta1) * batch_w_grad[i];
        
        // v-buffer direction
        v_b[i] = (beta2 * v_b[i].array() + (1.0 - beta2) * batch_b_grad[i].array().square()).matrix();
        v_w[i] = (beta2 * v_w[i].array() + (1.0 - beta2) * batch_w_grad[i].array().square()).matrix();
        
        // step direction
        step_b[i] = ((m_b[i].array() / bias_corr1) / ((v_b[i].array() / bias_corr2).sqrt() + epsilon)).matrix();
        step_w[i] = ((m_w[i].array() / bias_corr1) / ((v_w[i].array() / bias_corr2).sqrt() + epsilon)).matrix();
    }
}
 

// upgrade_direction
void Adam::update_grad(const Eigen::VectorXd& b_grad, const Eigen::MatrixXd& w_grad, int layer_index) {
    batch_b_grad[layer_index] += b_grad;
    batch_w_grad[layer_index] += w_grad;
}
 
 
// get-bias_grad
const std::vector<Eigen::VectorXd>& Adam::get_bias_grad() {
    return step_b;
}
 
 
// get_weight_grad
const std::vector<Eigen::MatrixXd>& Adam::get_weight_grad() {
    return step_w;
}
 
 
// train
void Adam::train(Dataset& dset, uint n_epochs, uint batch_size, std::shared_ptr<LossFunction> loss_func, std::shared_ptr<LearningRateScheduler> lrs) {
    
    // validate model pointer
    if (mdl == nullptr) {
        throw std::runtime_error("Adam::train: no model is bound; call bind_model(model) before training.");
    }

    // validate model structure
    std::vector<uint> structure = mdl->get_structure();
    if (structure.size() < 2) {
        throw std::runtime_error("Adam::train: the model has no dense layers; add at least one layer with add_layer before training.");
    }
    if (structure.size() - 1 != batch_b_grad.size()) {
        throw std::runtime_error("Adam::train: the model's structure changed after bind_model; call bind_model(model) again.");
    }

    // validate the training configurations
    if (n_epochs == 0) {
        throw std::invalid_argument("Adam::train: n_epochs must be at least 1.");
    }
    if (batch_size == 0) {
        throw std::invalid_argument("Adam::train: batch_size must be at least 1.");
    }
    if (!loss_func) {
        throw std::invalid_argument("Adam::train: loss_func must not be None.");
    }
    if (!lrs) {
        throw std::invalid_argument("Adam::train: lrs (learning-rate scheduler) must not be None.");
    }
    if (dset.n_train_points == 0) {
        throw std::invalid_argument("Adam::train: the dataset has no training data; call set_train_data first.");
    }
    if (dset.n_test_points == 0) {
        throw std::invalid_argument("Adam::train: the dataset has no test data; call set_test_data first.");
    }

    // validate dataset
    mdl->validate_dataset(dset);

    uint t = 1;
 
    double train_loss;
    double test_loss;
 
    uint batch_through;
    
    // epoch loop
    for (uint epoch = 0; epoch < n_epochs; epoch++) {
        reset_grad();
 
        train_loss = 0;
        test_loss = 0;
 
        batch_through = 0;
        
        // train loop
        for (uint point = 0; point < dset.n_train_points; point++) {
            mdl->forward_pass(dset.get_train_sample(point));
 
            train_loss += mdl->backward_pass(dset.get_train_label(point), loss_func, shared_from_this()) / dset.n_train_points;
            batch_through++;
 
            if (batch_through == batch_size) {
                divide_grad(batch_size);
                compute_step();
 
                mdl->update_parameters(shared_from_this(), lrs->get_lr(t));
                t++;
 
                reset_grad();
 
                batch_through = 0;
            }
        }
        
        // complete the train dataset
        if (batch_through != 0) {
            divide_grad(batch_through);
            compute_step();
            mdl->update_parameters(shared_from_this(), lrs->get_lr(t));
            t++;
        }
        
        // test loop
        for (uint point = 0; point < dset.n_test_points; point++) {
            test_loss += loss_func->aggr_func(mdl->predict(dset.get_test_sample(point)), dset.get_test_label(point));
        }
        
        // normalize the test loss
        test_loss /= dset.n_test_points;
 
        std::cout << "Epoch " << epoch << ":\n    train_loss = " << train_loss << "\n    test_loss = " << test_loss << "\n";
    }
}
