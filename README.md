# Intelligent Routing & Decision System

## PUSL2099 – Algorithms for Machine Learning

This project investigates a 100-city Travelling Salesperson Problem (TSP) using a Nearest Neighbor heuristic and a Multilayer Perceptron (MLP) trained to predict the next city. It also compares five gradient-based optimization algorithms.

## Project Features

- Loads and validates a 100 × 100 distance matrix.
- Generates reference routes using the Nearest Neighbor algorithm.
- Trains an MLP with architecture 300 → 64 → 100.
- Compares SGD, Momentum, Adam, RMSprop, and AdaGrad.
- Evaluates training accuracy, test accuracy, training loss, and training time.
- Produces five comparison and learning-curve graphs.
- Validates the predicted TSP route.

## Final Experimental Results

| Optimizer | Training Accuracy | Test Accuracy | Final Loss | Training Time |
|---|---:|---:|---:|---:|
| SGD | 100.00% | 98.18% | 0.0028 | 42.04 s |
| Momentum | 100.00% | 98.33% | 0.0028 | 44.18 s |
| Adam | 99.65% | 97.07% | 0.0195 | 84.25 s |
| RMSprop | 97.69% | 96.57% | 0.2445 | 65.37 s |
| AdaGrad | 95.78% | 95.25% | 0.1862 | 57.12 s |

These results are from one recorded execution; training times may vary between runs.

## TSP Route Validation

- Number of unique cities visited: 100
- Route length, including return to the starting city: 101
- Nearest Neighbor distance: 991.46
- MLP distance: 991.46
- Selected optimizer for route generation: Momentum

The MLP reproduced the Nearest Neighbor route in this run. This does not establish global TSP optimality or an improvement over the reference heuristic.

## How to Run

1. Install Python and the required packages: `pip install numpy matplotlib`
2. Keep `main.py` and `tsp_data_100_distance_matrix.csv` in the same folder.
3. Run `python main.py` (or `python3 main.py` on macOS).
4. Review the generated CSV results and five PNG graphs.

## Project Files

- `main.py` – Main implementation
- `tsp_data_100_distance_matrix.csv` – Distance matrix
- `optimizer_results.csv` – Final optimizer comparison
- `optimizer_epoch_history.csv` – Results by epoch
- `accuracy_vs_epochs.png` – Test accuracy across epochs
- `loss_vs_epochs.png` – Training loss across epochs
- `test_accuracy_comparison.png` – Final test accuracy comparison
- `training_loss_comparison.png` – Final training loss comparison
- `training_time_comparison.png` – Training time comparison

## Module

PUSL2099 – Algorithms for Machine Learning

University of Plymouth / NSBM Green University
