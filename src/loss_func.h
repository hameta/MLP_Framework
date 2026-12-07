#pragma once
#include "eigen3/Eigen/Dense"
#include <memory>



// LossFunction (abstract)
class LossFunction {
    protected:
    std::string loss_func_type;


    public:

    // destructor
    virtual ~LossFunction() = default;

    
    // vectorized function
    virtual Eigen::VectorXd vec_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) = 0;


    // vectorized derivative
    virtual Eigen::VectorXd vec_drv(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) = 0;


    // aggregate function
    virtual double aggr_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label) = 0;


    // get_type
    std::string get_type();
};



// MeanSquaredError
class MeanSquaredError : public LossFunction {
    public:

    // constructor
    MeanSquaredError();


    // vectorized function
    Eigen::VectorXd vec_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label);


    // vectorized derivative
    Eigen::VectorXd vec_drv(const Eigen::VectorXd& pred, const Eigen::VectorXd& label);


    // aggregate function
    double aggr_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label);
};



// BinaryCrossEntropy
class BinaryCrossEntropy : public LossFunction {
    public:

    // constructor
    BinaryCrossEntropy();


    // vectorized function
    Eigen::VectorXd vec_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label);


    // vectorized derivative
    Eigen::VectorXd vec_drv(const Eigen::VectorXd& pred, const Eigen::VectorXd& label);


    // vectorized derivative (from sigmoid output)
    Eigen::VectorXd vec_drv_from_sigmoid(const Eigen::VectorXd& output, const Eigen::VectorXd& label);


    // aggregate function
    double aggr_func(const Eigen::VectorXd& pred, const Eigen::VectorXd& label);
};



// instantiating loss function types

// MeanSquaredError
inline std::shared_ptr<LossFunction> mean_squared_error = std::make_shared<MeanSquaredError>();


// BinaryCrossEntropy
inline std::shared_ptr<LossFunction> binary_cross_entropy = std::make_shared<BinaryCrossEntropy>();
