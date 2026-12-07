#pragma once

#include <cstdint>
#include <cstddef>

#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <string>

#include <eigen3/Eigen/Dense>



// Dataset
class Dataset {
    private:

    // attributes
    std::vector<Eigen::VectorXd> train_samples;
    std::vector<Eigen::VectorXd> train_labels;
    std::vector<size_t> train_index_map;

    std::vector<Eigen::VectorXd> test_samples;
    std::vector<Eigen::VectorXd> test_labels;
    std::vector<size_t> test_index_map;


    public:

    // attributes
    uint n_train_points = 0;
    uint n_test_points = 0;


    // set_train_data
    void set_train_data(const std::vector<Eigen::VectorXd>& samples, const std::vector<Eigen::VectorXd>& labels);


    // set_test_data
    void set_test_data(const std::vector<Eigen::VectorXd>& samples, const std::vector<Eigen::VectorXd>& labels);


    // get_train_sample
    const Eigen::VectorXd& get_train_sample(size_t index);


    // get_train_label
    const Eigen::VectorXd& get_train_label(size_t index);


    // get_test_sample
    const Eigen::VectorXd& get_test_sample(size_t index);


    // get_test_label
    const Eigen::VectorXd& get_test_label(size_t index);


    // shuffle_train
    void shuffle_train();


    // shuffle_test
    void shuffle_test();

    
    size_t get_train_index(size_t index);


    size_t get_test_index(size_t index);
};
