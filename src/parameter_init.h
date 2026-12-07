#pragma once
#include "eigen3/Eigen/Dense"
#include <memory>



// BiasInit
class BiasInit {
    public:

    // destructor
    virtual ~BiasInit() = default;


    // init
    virtual Eigen::VectorXd init(uint n_nodes) = 0;
};



// BiasZeroInit
class BiasZeroInit : public BiasInit {
    public:

    // init
    Eigen::VectorXd init(uint n_nodes);
};



// PresetBiasInit (reused biases from a saved model)
class PresetBiasInit : public BiasInit {
    private:
 
    Eigen::VectorXd preset_biases;
 
 
    public:
 
    PresetBiasInit(const Eigen::VectorXd& preset_biases_);
 
 
    Eigen::VectorXd init(uint n_nodes);
};



// WeightInit
class WeightInit {
    public:

    // destructor
    virtual ~WeightInit() = default;


    // init
    virtual Eigen::MatrixXd init(uint n_in, uint n_out) = 0;
};



// XavierInit
class XavierInit : public WeightInit {
    public:

    // init
    Eigen::MatrixXd init(uint n_in, uint n_out);
};



// HeInit
class HeInit : public WeightInit {
    public:

    // init
    Eigen::MatrixXd init(uint n_in, uint n_out);
};
 
 

// PresetWeightInit (reused weights from a saved model)
class PresetWeightInit : public WeightInit {
    private:
 
    Eigen::MatrixXd preset_weights;
 
 
    public:
 
    PresetWeightInit(const Eigen::MatrixXd& preset_weights_);
 
 
    Eigen::MatrixXd init(uint n_in, uint n_out);
};




// instantiating parameter initialization techniques

// BiasZeroInit
inline std::shared_ptr<BiasInit> bias_zero_init = std::make_shared<BiasZeroInit>();


// XavierInit
inline std::shared_ptr<WeightInit> xavier_init = std::make_shared<XavierInit>();


// HeInit
inline std::shared_ptr<WeightInit> he_init = std::make_shared<HeInit>();
