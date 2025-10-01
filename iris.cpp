#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <cmath>
#include <functional>
#include <iomanip>
#include <random>
#include <algorithm>
#include <map>
#include <numeric>

#include "megatron.hpp"
#include "matrix.hpp"

// A simple struct to hold the raw loaded data before processing
struct IrisRecord {
    std::vector<double> features;
    std::string species;
};

// --- Data Loading and Preprocessing Functions ---

// 1. Load the raw data from the CSV file
std::vector<IrisRecord> load_iris_data(const std::string& filepath) {
    std::vector<IrisRecord> records;
    std::ifstream file(filepath);
    std::string line;

    if (!file.is_open()) {
        std::cerr << "FATAL: Could not open file " << filepath << std::endl;
        exit(1);
    }

    // Skip the header line
    std::getline(file, line);

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string field;
        IrisRecord record;

        // Skip the Id column
        std::getline(ss, field, ',');

        // Read the 4 feature columns
        for (int i = 0; i < 4; ++i) {
            std::getline(ss, field, ',');
            record.features.push_back(std::stod(field));
        }

        // Read the species column
        std::getline(ss, field, ',');
        record.species = field;

        records.push_back(record);
    }

    file.close();
    return records;
}

// 2. Standardize features: (value - mean) / std_dev
void standardize_features(std::vector<IrisRecord>& records) {
    if (records.empty()) return;

    const size_t num_features = 4;
    std::vector<double> means(num_features, 0.0);
    std::vector<double> std_devs(num_features, 0.0);

    // Calculate means
    for (const auto& rec : records) {
        for (size_t i = 0; i < num_features; ++i) {
            means[i] += rec.features[i];
        }
    }
    for (size_t i = 0; i < num_features; ++i) {
        means[i] /= records.size();
    }

    // Calculate standard deviations
    for (const auto& rec : records) {
        for (size_t i = 0; i < num_features; ++i) {
            std_devs[i] += (rec.features[i] - means[i]) * (rec.features[i] - means[i]);
        }
    }
    for (size_t i = 0; i < num_features; ++i) {
        std_devs[i] = std::sqrt(std_devs[i] / records.size());
        // Avoid division by zero if a feature is constant
        if (std_devs[i] < 1e-9) {
            std_devs[i] = 1.0;
        }
    }
    
    // Apply standardization
    for (auto& rec : records) {
        for (size_t i = 0; i < num_features; ++i) {
            rec.features[i] = (rec.features[i] - means[i]) / std_devs[i];
        }
    }
}


int main() {
    // --- 1. Load and Prepare Data ---
    std::vector<IrisRecord> all_data = load_iris_data("Iris.csv");
    if (all_data.empty()) {
        return 1;
    }
    
    // Normalize the input features
    standardize_features(all_data);

    // --- 2. Create One-Hot Encoded Outputs ---
    // Map species names to an integer index (0, 1, 2)
    std::map<std::string, size_t> species_map;
    size_t species_idx = 0;
    for (const auto& rec : all_data) {
        if (species_map.find(rec.species) == species_map.end()) {
            species_map[rec.species] = species_idx++;
        }
    }

    // --- 3. Shuffle and Split Data (80% train, 20% test) ---
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(all_data.begin(), all_data.end(), g);

    size_t train_size = static_cast<size_t>(all_data.size() * 0.8);
    
    Matrix train_inputs(train_size, 4, 0);
    Matrix train_outputs(train_size, 3, 0);
    Matrix test_inputs(all_data.size() - train_size, 4, 0);
    Matrix test_outputs(all_data.size() - train_size, 3, 0);

    for (size_t i = 0; i < all_data.size(); ++i) {
        const auto& record = all_data[i];
        size_t correct_idx = species_map.at(record.species);

        if (i < train_size) { // Add to training set
            for (size_t j = 0; j < 4; ++j) train_inputs[i][j] = record.features[j];
            train_outputs[i][correct_idx] = 1.0;
        } else { // Add to testing set
            size_t test_i = i - train_size;
            for (size_t j = 0; j < 4; ++j) test_inputs[test_i][j] = record.features[j];
            test_outputs[test_i][correct_idx] = 1.0;
        }
    }

    // --- 4. Define Activation Functions and Create Megatron ---
    Activation sigmoid = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
    Activation dvSigmoid = [&sigmoid](double z) { double sig_z = sigmoid(z); return sig_z * (1.0 - sig_z); };

    // Network architecture: 4 inputs -> 8 hidden neurons -> 3 output neurons
    const size_t inputDim = 4;
    const std::vector<size_t> tronSizes = {8, 3};
    Megatron nn(inputDim, tronSizes, sigmoid, dvSigmoid);

    // --- 5. Train the Network ---
    const double learningRate = 0.05;
    const double gradientThreshold = 1e-3;
    std::cout << "Training Megatron on the Iris dataset..." << std::endl;
    nn.train(train_inputs, train_outputs, learningRate, gradientThreshold);
    std::cout << "Training complete." << std::endl;

    // --- 6. Evaluate the Network on the Test Set ---
    int correct_predictions = 0;
    for (size_t i = 0; i < test_inputs.rows(); ++i) {
        std::vector<double> prediction = nn.compute(test_inputs[i]);
        
        // Find the index of the neuron with the highest output
        auto max_it = std::max_element(prediction.begin(), prediction.end());
        size_t predicted_idx = std::distance(prediction.begin(), max_it);

        // Find the true index from the one-hot encoded output
        size_t true_idx = 0;
        for (size_t j = 0; j < test_outputs.cols(); ++j) {
            if (test_outputs[i][j] == 1.0) {
                true_idx = j;
                break;
            }
        }

        if (predicted_idx == true_idx) {
            correct_predictions++;
        }
    }
    
    double accuracy = static_cast<double>(correct_predictions) / test_inputs.rows() * 100.0;
    std::cout << "\n--- Evaluation Results ---" << std::endl;
    std::cout << "Correct Predictions: " << correct_predictions << "/" << test_inputs.rows() << std::endl;
    std::cout << "Accuracy on Test Set: " << std::fixed << std::setprecision(2) << accuracy << "%" << std::endl;

    return 0;
}