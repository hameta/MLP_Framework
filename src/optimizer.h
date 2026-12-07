#pragma once

#include <cstdint>
#include "lr_scheduler.h"
#include "dataset.h"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>


// Forward declarations to resolve circular dependency
class Model;
class LossFunction;


// Optimizer
class Optimizer {
    protected:

    // attributes
    Model* mdl = nullptr;


    public:

    // constructor (explicit)
    Optimizer() = default;


    // destructor
    virtual ~Optimizer();


    // update_grad
    virtual void update_grad(const Eigen::VectorXd& b_grad, const Eigen::MatrixXd& w_grad, int layer_index) = 0;


    // get_bias_grad
    virtual const std::vector<Eigen::VectorXd>& get_bias_grad() = 0;


    // get_weight_grad
    virtual const std::vector<Eigen::MatrixXd>& get_weight_grad() = 0;


    // bind_model
    virtual void bind_model(Model& mdl_) = 0;
};



// BatchGradientDescent
class MiniBatchGradientDescent : public Optimizer,
                                 public std::enable_shared_from_this<MiniBatchGradientDescent> {
    private:

    // attributes
    std::vector<Eigen::VectorXd> batch_b_grad;
    std::vector<Eigen::MatrixXd> batch_w_grad;


    // methods

    // reset_grad
    void reset_grad();


    // divide_grad
    void divide_grad(uint batch_size);


    public:

    // constructor
    MiniBatchGradientDescent();


    // bind_model
    void bind_model(Model& mdl_);


    // update_grad
    void update_grad(const Eigen::VectorXd& b_grad, const Eigen::MatrixXd& w_grad, int layer_index);


    // get_bias_grad
    const std::vector<Eigen::VectorXd>& get_bias_grad();


    // get_weight_grad
    const std::vector<Eigen::MatrixXd>& get_weight_grad();


    // train
    void train(Dataset& dset, uint n_epochs, uint batch_size,  std::shared_ptr<LossFunction> loss_func, std::shared_ptr<LearningRateScheduler> lrs);
};




class Adam : public Optimizer,
             public std::enable_shared_from_this<Adam> {
    private:
 
    double beta1;
    double beta2;
    double epsilon;
    uint adam_t;
 
    std::vector<Eigen::VectorXd> batch_b_grad;
    std::vector<Eigen::MatrixXd> batch_w_grad;
 
    std::vector<Eigen::VectorXd> m_b;
    std::vector<Eigen::MatrixXd> m_w;
    std::vector<Eigen::VectorXd> v_b;
    std::vector<Eigen::MatrixXd> v_w;
 
    std::vector<Eigen::VectorXd> step_b;
    std::vector<Eigen::MatrixXd> step_w;
 
 
    void reset_grad();
 
 
    void divide_grad(uint batch_size);
 
 
    void reset_moments();
 
 
    void compute_step();
 
 
    public:
 
    Adam(double beta1_ = 0.9, double beta2_ = 0.999, double epsilon_ = 1e-8);
 
 
    void configure(double beta1_, double beta2_, double epsilon_);
 
 
    double get_beta1();
 
 
    double get_beta2();
 
 
    double get_epsilon();
 
 
    void bind_model(Model& mdl_);
 
 
    void update_grad(const Eigen::VectorXd& b_grad, const Eigen::MatrixXd& w_grad, int layer_index);
 
 
    const std::vector<Eigen::VectorXd>& get_bias_grad();
 
 
    const std::vector<Eigen::MatrixXd>& get_weight_grad();
 
 
    void train(Dataset& dset, uint n_epochs, uint batch_size, std::shared_ptr<LossFunction> loss_func, std::shared_ptr<LearningRateScheduler> lrs);
};
