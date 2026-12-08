#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>

#include "../src/model.h"
#include "../src/layers.h"
#include "../src/loss_func.h"
#include "../src/act_func.h"
#include "../src/parameter_init.h"
#include "../src/dataset.h"
#include "../src/optimizer.h"
#include "../src/lr_scheduler.h"

namespace py = pybind11;



// Trampoline class for abstract Optimizer base
class PyOptimizer : public Optimizer {
public:
    using Optimizer::Optimizer;

    void update_grad(const Eigen::VectorXd& b_grad, const Eigen::MatrixXd& w_grad, int layer_index) override {
        PYBIND11_OVERRIDE_PURE(void, Optimizer, update_grad, b_grad, w_grad, layer_index);
    }

    const std::vector<Eigen::VectorXd>& get_bias_grad() override {
        PYBIND11_OVERRIDE_PURE(const std::vector<Eigen::VectorXd>&, Optimizer, get_bias_grad);
    }

    const std::vector<Eigen::MatrixXd>& get_weight_grad() override {
        PYBIND11_OVERRIDE_PURE(const std::vector<Eigen::MatrixXd>&, Optimizer, get_weight_grad);
    }

    void bind_model(Model& mdl_) override {
        PYBIND11_OVERRIDE_PURE(void, Optimizer, bind_model, mdl_);
    }
};



// pybind11 module
PYBIND11_MODULE(mlp_framework, m) {
    m.doc() = "C++ Multi-Layer Perceptron Framework";

    // ACTIVATION FUNCTIONS

    // Base class
    py::class_<ActivationFunction, std::shared_ptr<ActivationFunction>>(m, "ActivationFunction")
        .def("get_type", &ActivationFunction::get_type);

    // Derived classes
    py::class_<Sigmoid, ActivationFunction, std::shared_ptr<Sigmoid>>(m, "Sigmoid").def(py::init<>());
    py::class_<ReLU, ActivationFunction, std::shared_ptr<ReLU>>(m, "ReLU").def(py::init<>());
    py::class_<Tanh, ActivationFunction, std::shared_ptr<Tanh>>(m, "Tanh").def(py::init<>());

    // Expose stable, reference-counted instances
    m.attr("sigmoid") = std::make_shared<Sigmoid>();
    m.attr("relu") = std::make_shared<ReLU>();
    m.attr("tanh") = std::make_shared<Tanh>();



    // LOSS FUNCTIONS 

    // Base class
    py::class_<LossFunction, std::shared_ptr<LossFunction>>(m, "LossFunction")
        .def("get_type", &LossFunction::get_type);

    // Derived classes
    py::class_<MeanSquaredError, LossFunction, std::shared_ptr<MeanSquaredError>>(m, "MeanSquaredError").def(py::init<>());
    py::class_<BinaryCrossEntropy, LossFunction, std::shared_ptr<BinaryCrossEntropy>>(m, "BinaryCrossEntropy").def(py::init<>());

    m.attr("mean_squared_error") = std::make_shared<MeanSquaredError>();
    m.attr("binary_cross_entropy") = std::make_shared<BinaryCrossEntropy>();



    // PARAMETER INITIALIZERS

    // Base classes
    py::class_<BiasInit, std::shared_ptr<BiasInit>>(m, "BiasInit");
    py::class_<WeightInit, std::shared_ptr<WeightInit>>(m, "WeightInit");

    // Derived classes
    py::class_<BiasZeroInit, BiasInit, std::shared_ptr<BiasZeroInit>>(m, "BiasZeroInit").def(py::init<>());
    py::class_<XavierInit, WeightInit, std::shared_ptr<XavierInit>>(m, "XavierInit").def(py::init<>());
    py::class_<HeInit, WeightInit, std::shared_ptr<HeInit>>(m, "HeInit").def(py::init<>());
    py::class_<PresetBiasInit, BiasInit, std::shared_ptr<PresetBiasInit>>(m, "PresetBiasInit").def(py::init<const Eigen::VectorXd&>(), py::arg("preset_biases"));
    py::class_<PresetWeightInit, WeightInit, std::shared_ptr<PresetWeightInit>>(m, "PresetWeightInit").def(py::init<const Eigen::MatrixXd&>(), py::arg("preset_weights"));

    m.attr("bias_zero_init") = std::make_shared<BiasZeroInit>();
    m.attr("xavier_init") = std::make_shared<XavierInit>();
    m.attr("he_init") = std::make_shared<HeInit>();



    // 4. LAYERS 

    // NodeLayer
    py::class_<NodeLayer, std::shared_ptr<NodeLayer>>(m, "NodeLayer")
        .def("get_nodes", &NodeLayer::get_nodes, py::return_value_policy::reference_internal)
        .def("get_node_count", &NodeLayer::get_node_count);

    // Denselayer
    py::class_<DenseLayer, NodeLayer, std::shared_ptr<DenseLayer>>(m, "DenseLayer")
        .def("get_buffer", &DenseLayer::get_buffer, py::return_value_policy::reference_internal)
        .def("get_weights", &DenseLayer::get_weights, py::return_value_policy::reference_internal)
        .def("get_biases", &DenseLayer::get_biases, py::return_value_policy::reference_internal)
        .def("get_act_func", &DenseLayer::get_act_func);
    
        

    // MODEL

    // Model
    py::class_<Model, std::shared_ptr<Model>>(m, "Model")
        .def(py::init<uint>(), py::arg("n_nodes_in_input_layer"))
        .def(py::init<std::string>(), py::arg("file_path"))
        .def("add_layer", &Model::add_layer,
            py::arg("n_nodes"),
            py::arg("act_func"),
            py::arg("w_init"),
            py::arg("b_init"))
        .def("get_structure", &Model::get_structure)
        .def("forward_pass", &Model::forward_pass, py::arg("input"))
        .def("backward_pass", &Model::backward_pass, 
            py::arg("label"), 
            py::arg("loss_func"), 
            py::arg("opt"))
        .def("update_parameters", &Model::update_parameters, 
            py::arg("opt"), 
            py::arg("lr"))
        .def("predict", &Model::predict, py::arg("input"))
        .def("save", &Model::save, py::arg("file_path"))
        .def("validate_dataset", &Model::validate_dataset, py::arg("dset"))
        .def("get_layer", &Model::get_layer, py::arg("layer_index"));

    

    // DATASET
    
    // Dataset
    py::class_<Dataset, std::shared_ptr<Dataset>>(m, "Dataset")
        .def(py::init<>())
        .def_readwrite("n_train_points", &Dataset::n_train_points)
        .def_readwrite("n_test_points", &Dataset::n_test_points)
        .def("set_train_data", &Dataset::set_train_data, py::arg("samples"), py::arg("labels"))
        .def("set_test_data", &Dataset::set_test_data, py::arg("samples"), py::arg("labels"))
        .def("get_train_sample", &Dataset::get_train_sample, py::arg("index"))
        .def("get_train_label", &Dataset::get_train_label, py::arg("index"))
        .def("get_test_sample", &Dataset::get_test_sample, py::arg("index"))
        .def("get_test_label", &Dataset::get_test_label, py::arg("index"))
        .def("shuffle_train", &Dataset::shuffle_train)
        .def("shuffle_test", &Dataset::shuffle_test)
        .def("get_train_index", &Dataset::get_train_index, py::arg("index"))
        .def("get_test_index", &Dataset::get_test_index, py::arg("index"));

    

    // LEARNING RATE SCHEDULERS

    // Base class
    py::class_<LearningRateScheduler, std::shared_ptr<LearningRateScheduler>>(m, "LearningRateScheduler")
        .def("get_lr", &LearningRateScheduler::get_lr, py::arg("t"));

    // StepDecay
    py::class_<StepDecay, LearningRateScheduler, std::shared_ptr<StepDecay>>(m, "StepDecay")
        .def(py::init<double, double, double>(), 
            py::arg("start_lr"), 
            py::arg("decay_factor"), 
            py::arg("step_size"))
        .def("reset", &StepDecay::reset, 
            py::arg("start_lr"), 
            py::arg("decay_factor"), 
            py::arg("step_size"))
        .def("get_lr", &StepDecay::get_lr, py::arg("t"));

    // ExponentialDecay
    py::class_<ExponentialDecay, LearningRateScheduler, std::shared_ptr<ExponentialDecay>>(m, "ExponentialDecay")
        .def(py::init<double, double>(), 
            py::arg("start_lr"), 
            py::arg("decay_coefficient"))
        .def("reset", &ExponentialDecay::reset, 
            py::arg("start_lr"), 
            py::arg("decay_coefficient"))
        .def("get_lr", &ExponentialDecay::get_lr, py::arg("t"));

    

    // OPTIMIZERS
    
    // Base class
    py::class_<Optimizer, PyOptimizer, std::shared_ptr<Optimizer>>(m, "Optimizer")
        .def(py::init<>())
        .def("update_grad", &Optimizer::update_grad, py::arg("b_grad"), py::arg("w_grad"), py::arg("layer_index"))
        .def("get_bias_grad", &Optimizer::get_bias_grad)
        .def("get_weight_grad", &Optimizer::get_weight_grad)
        .def("bind_model", &Optimizer::bind_model, py::arg("mdl_"), py::keep_alive<1, 2>());

    // MiniBatchGradientDescent
    py::class_<MiniBatchGradientDescent, Optimizer, std::shared_ptr<MiniBatchGradientDescent>>(m, "MiniBatchGradientDescent")
        .def(py::init<>())
        .def("update_grad", &MiniBatchGradientDescent::update_grad, py::arg("b_grad"), py::arg("w_grad"), py::arg("layer_index"))
        .def("get_bias_grad", &MiniBatchGradientDescent::get_bias_grad)
        .def("get_weight_grad", &MiniBatchGradientDescent::get_weight_grad)
        .def("bind_model", &MiniBatchGradientDescent::bind_model, py::arg("mdl_"), py::keep_alive<1, 2>())
        .def("train", &MiniBatchGradientDescent::train,
            py::arg("dset"),
            py::arg("n_epochs"),
            py::arg("batch_size"),
            py::arg("loss_func"),
            py::arg("lrs"));

    // Adam
    py::class_<Adam, Optimizer, std::shared_ptr<Adam>>(m, "Adam")
        .def(py::init<double, double, double>(),
            py::arg("beta1") = 0.9,
            py::arg("beta2") = 0.999,
            py::arg("epsilon") = 1e-8)
        .def("configure", &Adam::configure,
            py::arg("beta1"),
            py::arg("beta2"),
            py::arg("epsilon"))
        .def("get_beta1", &Adam::get_beta1)
        .def("get_beta2", &Adam::get_beta2)
        .def("get_epsilon", &Adam::get_epsilon)
        .def("update_grad", &Adam::update_grad, py::arg("b_grad"), py::arg("w_grad"), py::arg("layer_index"))
        .def("get_bias_grad", &Adam::get_bias_grad)
        .def("get_weight_grad", &Adam::get_weight_grad)
        .def("bind_model", &Adam::bind_model, py::arg("mdl_"), py::keep_alive<1, 2>())
        .def("train", &Adam::train,
            py::arg("dset"),
            py::arg("n_epochs"),
            py::arg("batch_size"),
            py::arg("loss_func"),
            py::arg("lrs"));
}