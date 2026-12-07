#pragma once
#include "eigen3/Eigen/Dense"
#include <string>
#include <memory>



// ActivationFunction (abstract)
class ActivationFunction {
    protected:

    // attributes
    std::string act_func_type;


    public:

    // destructor
    virtual ~ActivationFunction() = default;


    // vectorized function
    virtual Eigen::VectorXd vec_func(const Eigen::VectorXd& x) = 0;


    // vectorized derivative
    virtual Eigen::VectorXd vec_drv(const Eigen::VectorXd& x) = 0;


    // get_type
    std::string get_type();
};



// Sigmoid
class Sigmoid : public ActivationFunction {
    public:

    // constructor
    Sigmoid();


    // vectorized function
    Eigen::VectorXd vec_func(const Eigen::VectorXd& x);


    // vectorized derivative
    Eigen::VectorXd vec_drv(const Eigen::VectorXd& x);


    // vectorized derivative (with precomputed sigmoid value)
    Eigen::VectorXd vec_drv_from_output(const Eigen::VectorXd& x);
};



// ReLU
class ReLU : public ActivationFunction {
    public:

    // constructor
    ReLU();


    // vectorized function
    Eigen::VectorXd vec_func(const Eigen::VectorXd& x);


    // vectorized derivative
    Eigen::VectorXd vec_drv(const Eigen::VectorXd& x);
};



// Tanh
class Tanh : public ActivationFunction {
    public:

    // constructor
    Tanh();


    // vectorized function
    Eigen::VectorXd vec_func(const Eigen::VectorXd& x);


    // vectorized derivative
    Eigen::VectorXd vec_drv(const Eigen::VectorXd& x);


    // vectorized derivative (with precomputed tanh value)
    Eigen::VectorXd vec_drv_from_output(const Eigen::VectorXd& x);
};



// instantiating activation function types

// Sigmoid
inline std::shared_ptr<ActivationFunction> sigmoid = std::make_shared<Sigmoid>();


// ReLU
inline std::shared_ptr<ActivationFunction> relu = std::make_shared<ReLU>();


// Tanh
inline std::shared_ptr<ActivationFunction> tanh_act = std::make_shared<Tanh>();
