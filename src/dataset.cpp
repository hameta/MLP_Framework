#include "dataset.h"



// Dataset

// set_train_data
void Dataset::set_train_data(const std::vector<Eigen::VectorXd>& samples, const std::vector<Eigen::VectorXd>& labels) {
    if (samples.size() != labels.size()) {
        throw std::invalid_argument("Dataset::set_train_data: got " + std::to_string(samples.size()) + " samples but " + std::to_string(labels.size()) + " labels; every sample needs exactly one label.");
    }

    train_samples = samples;
    train_labels = labels;

    // update the number of data points
    n_train_points = samples.size();

    // set up the index map
    train_index_map.resize(samples.size());
    std::iota(train_index_map.begin(), train_index_map.end(), 0);
}


// set_test_data
void Dataset::set_test_data(const std::vector<Eigen::VectorXd>& samples, const std::vector<Eigen::VectorXd>& labels) {
    if (samples.size() != labels.size()) {
        throw std::invalid_argument("Dataset::set_test_data: got " + std::to_string(samples.size()) + " samples but " + std::to_string(labels.size()) + " labels; every sample needs exactly one label.");
    }

    test_samples = samples;
    test_labels = labels;

    // update the number of data points
    n_test_points = samples.size();

    // set up the index map
    test_index_map.resize(samples.size());
    std::iota(test_index_map.begin(), test_index_map.end(), 0);
}


// get_train_sample
const Eigen::VectorXd& Dataset::get_train_sample(size_t index) {
    if (index >= train_index_map.size()) {
        throw std::out_of_range("Dataset::get_train_sample: index " + std::to_string(index) + " is out of range for " + std::to_string(train_index_map.size()) + " train points.");
    }
    return train_samples[train_index_map[index]];
}


// get_train_label
const Eigen::VectorXd& Dataset::get_train_label(size_t index) {
    if (index >= train_index_map.size()) {
        throw std::out_of_range("Dataset::get_train_label: index " + std::to_string(index) + " is out of range for " + std::to_string(train_index_map.size()) + " train points.");
    }
    return train_labels[train_index_map[index]];
}


// get_test_sample
const Eigen::VectorXd& Dataset::get_test_sample(size_t index) {
    if (index >= test_index_map.size()) {
        throw std::out_of_range("Dataset::get_test_sample: index " + std::to_string(index) + " is out of range for " + std::to_string(test_index_map.size()) + " test points.");
    }
    return test_samples[test_index_map[index]];
}


// get_test_label
const Eigen::VectorXd& Dataset::get_test_label(size_t index) {
    if (index >= test_index_map.size()) {
        throw std::out_of_range("Dataset::get_test_label: index " + std::to_string(index) + " is out of range for " + std::to_string(test_index_map.size()) + " test points.");
    }
    return test_labels[test_index_map[index]];
}


// shuffle_train
void Dataset::shuffle_train() {

    // initialize the random number generator
    std::random_device rd;
    std::mt19937 g(rd());
    
    // shuffle the train index map
    std::shuffle(train_index_map.begin(), train_index_map.end(), g);
}


// shuffle_test
void Dataset::shuffle_test() {

    // initialize the random number generator
    std::random_device rd;
    std::mt19937 g(rd());
    
    // shuffle the test index map
    std::shuffle(test_index_map.begin(), test_index_map.end(), g);
}


size_t Dataset::get_train_index(size_t index) {
    if (index >= train_index_map.size()) {
        throw std::out_of_range("Dataset::get_train_index: index " + std::to_string(index) + " is out of range for " + std::to_string(train_index_map.size()) + " train points.");
    }
    return train_index_map[index];
}


size_t Dataset::get_test_index(size_t index) {
    if (index >= test_index_map.size()) {
        throw std::out_of_range("Dataset::get_test_index: index " + std::to_string(index) + " is out of range for " + std::to_string(test_index_map.size()) + " test points.");
    }
    return test_index_map[index];
}