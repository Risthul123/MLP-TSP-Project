from pathlib import Path
from time import perf_counter
import csv

import matplotlib.pyplot as plt
import numpy as np


DATA_DIR = Path(__file__).resolve().parent
CSV_FILE = DATA_DIR / "tsp_data_100_distance_matrix.csv"

EPOCHS = 100
SEED = 42
HIDDEN_SIZE = 64

# Learning rates from our experiments
LEARNING_RATES = {
    "SGD": 0.01,
    "Momentum": 0.001,
    "Adam": 0.001,
    "RMSprop": 0.001,
    "AdaGrad": 0.01,
}


def load_distances(filename):
    matrix = np.genfromtxt(
        filename,
        delimiter=",",
        skip_header=1,
        usecols=range(1, 101)
    )

    if matrix.shape != (100, 100):
        raise ValueError(
            f"Expected a 100x100 matrix; got {matrix.shape}"
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Distance matrix contains missing or infinite values"
        )

    if (matrix < 0).any():
        raise ValueError(
            "Distance matrix contains negative distances"
        )

    if not np.allclose(matrix, matrix.T):
        raise ValueError(
            "Distance matrix is not symmetric"
        )

    if not np.allclose(np.diag(matrix), 0):
        raise ValueError(
            "Distance matrix diagonal must be zero"
        )

    return matrix


# STEP 2: Nearest Neighbor TSP Algorithm

def route_distance(matrix, route):
    return float(
        sum(
            matrix[route[i], route[i + 1]]
            for i in range(len(route) - 1)
        )
    )


def nearest_neighbor(matrix, start_city=0):
    n = len(matrix)

    route = [start_city]
    visited = {start_city}
    current = start_city

    while len(visited) < n:

        next_city = None
        shortest = float("inf")

        for city in range(n):
            if city not in visited:
                if matrix[current, city] < shortest:
                    shortest = matrix[current, city]
                    next_city = city

        if next_city is None:
            raise ValueError("No unvisited city found")

        route.append(next_city)
        visited.add(next_city)
        current = next_city

    route.append(start_city)

    return route, route_distance(matrix, route)


# STEP 3: Prepare Training and Testing Data

def create_training_data(matrix, route):

    n = len(matrix)
    max_distance = float(np.max(matrix))

    X = []
    y = []

    visited = set()

    for i in range(n - 1):

        current = route[i]
        next_city = route[i + 1]

        visited.add(current)

        # Current city features
        current_vector = np.zeros(n)
        current_vector[current] = 1

        # Visited city features
        visited_vector = np.zeros(n)

        for city in visited:
            visited_vector[city] = 1

        # Distance features
        distance_vector = matrix[current] / max_distance

        features = np.concatenate([
            current_vector,
            visited_vector,
            distance_vector
        ])

        X.append(features)
        y.append(next_city)

    return np.array(X), np.array(y, dtype=int)


def prepare_dataset(matrix):

    # Generate routes from all starting cities
    routes = []

    for start in range(len(matrix)):
        route, distance = nearest_neighbor(matrix, start)
        routes.append(route)

    # Shuffle route IDs
    rng = np.random.default_rng(SEED)

    route_ids = rng.permutation(len(routes))

    # 80% training and 20% testing
    cut = int(0.8 * len(routes))

    train_ids = route_ids[:cut]
    test_ids = route_ids[cut:]

    def examples(ids):

        X_parts = []
        y_parts = []

        for j in ids:
            X_part, y_part = create_training_data(
                matrix, routes[j]
            )

            X_parts.append(X_part)
            y_parts.append(y_part)

        return (
            np.concatenate(X_parts),
            np.concatenate(y_parts)
        )

    X_train, y_train = examples(train_ids)
    X_test, y_test = examples(test_ids)

    return X_train, y_train, X_test, y_test


# STEP 4: MLP Architecture and Forward Propagation

def initialize_mlp(input_size, output_size):

    rng = np.random.default_rng(SEED)

    W1 = rng.standard_normal(
        (input_size, HIDDEN_SIZE)
    ) * np.sqrt(2 / input_size)

    b1 = np.zeros((1, HIDDEN_SIZE))

    W2 = rng.standard_normal(
        (HIDDEN_SIZE, output_size)
    ) * np.sqrt(2 / HIDDEN_SIZE)

    b2 = np.zeros((1, output_size))

    return [W1, b1, W2, b2]


def forward_propagation(X, W1, b1, W2, b2):

    # Hidden layer
    Z1 = X @ W1 + b1

    # ReLU activation
    A1 = np.maximum(0, Z1)

    # Output layer
    Z2 = A1 @ W2 + b2

    # Stable Softmax activation
    shifted = Z2 - np.max(
        Z2, axis=1, keepdims=True
    )

    exp_values = np.exp(shifted)

    A2 = exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )

    return Z1, A1, Z2, A2


def cross_entropy_loss(probabilities, y):

    selected = probabilities[
        np.arange(len(y)), y
    ]

    selected = np.clip(
        selected, 1e-12, 1.0
    )

    return float(
        -np.mean(np.log(selected))
    )


def calculate_accuracy(X, y, params):

    probabilities = forward_propagation(
        X, *params
    )[3]

    predictions = np.argmax(
        probabilities, axis=1
    )

    accuracy = np.mean(
        predictions == y
    ) * 100

    return float(accuracy)


# STEP 5: Backpropagation

def backpropagation(X, y, Z1, A1, A2, W2):

    m = len(y)

    # One-hot target encoding
    Y = np.zeros_like(A2)

    Y[np.arange(m), y] = 1

    # Output layer gradients
    dZ2 = A2 - Y

    dW2 = A1.T @ dZ2 / m

    db2 = np.sum(
        dZ2, axis=0, keepdims=True
    ) / m

    # Hidden layer gradients
    dZ1 = (dZ2 @ W2.T) * (Z1 > 0)

    dW1 = X.T @ dZ1 / m

    db1 = np.sum(
        dZ1, axis=0, keepdims=True
    ) / m

    return [dW1, db1, dW2, db2]


# STEP 6: Five Optimizers

def init_optimizer_state(name, params):

    if name == "Adam":

        return {
            "m": [np.zeros_like(p) for p in params],
            "v": [np.zeros_like(p) for p in params],
            "t": 0
        }

    if name in ("Momentum", "RMSprop", "AdaGrad"):

        return {
            "memory": [
                np.zeros_like(p) for p in params
            ]
        }

    return {}


def optimizer_step(name, params, gradients, state, lr):

    if name == "Adam":
        state["t"] += 1
        t = state["t"]

    for k in range(len(params)):

        g = gradients[k]

        # Standard SGD
        if name == "SGD":

            update = lr * g

        # SGD with Momentum
        elif name == "Momentum":

            state["memory"][k] = (
                0.9 * state["memory"][k] + g
            )

            update = lr * state["memory"][k]

        # Adam
        elif name == "Adam":

            m = state["m"]
            v = state["v"]

            m[k] = 0.9 * m[k] + 0.1 * g

            v[k] = (
                0.999 * v[k] +
                0.001 * (g ** 2)
            )

            m_hat = m[k] / (1 - 0.9 ** t)

            v_hat = v[k] / (1 - 0.999 ** t)

            update = (
                lr * m_hat /
                (np.sqrt(v_hat) + 1e-8)
            )

        # RMSprop
        elif name == "RMSprop":

            state["memory"][k] = (
                0.9 * state["memory"][k] +
                0.1 * (g ** 2)
            )

            update = (
                lr * g /
                (np.sqrt(state["memory"][k]) + 1e-8)
            )

        # AdaGrad
        elif name == "AdaGrad":

            state["memory"][k] += g ** 2

            update = (
                lr * g /
                (np.sqrt(state["memory"][k]) + 1e-8)
            )

        else:
            raise ValueError(
                f"Unknown optimizer: {name}"
            )

        # Update weights or biases
        params[k] -= update


# STEP 7: Train and Evaluate Optimizers

def train_optimizer(
    name,
    initial_params,
    X_train,
    y_train,
    X_test,
    y_test
):

    # Same initial parameters
    params = [
        p.copy() for p in initial_params
    ]

    state = init_optimizer_state(name, params)

    lr = LEARNING_RATES[name]

    rng = np.random.default_rng(SEED)

    loss_history = []
    train_accuracy_history = []
    test_accuracy_history = []
    epoch_times = []

    for epoch in range(EPOCHS):

        start = perf_counter()

        # Shuffle training examples
        indices = rng.permutation(len(X_train))

        for i in indices:

            # Batch size = 1
            X_batch = X_train[i:i + 1]
            y_batch = y_train[i:i + 1]

            # Forward propagation
            Z1, A1, Z2, A2 = forward_propagation(
                X_batch, *params
            )

            # Backpropagation
            gradients = backpropagation(
                X_batch,
                y_batch,
                Z1,
                A1,
                A2,
                params[2]
            )

            # Optimizer update
            optimizer_step(
                name,
                params,
                gradients,
                state,
                lr
            )

        epoch_times.append(
            perf_counter() - start
        )

        # Calculate training loss
        training_probs = forward_propagation(
            X_train, *params
        )[3]

        loss = cross_entropy_loss(
            training_probs, y_train
        )

        loss_history.append(loss)

        # Calculate training accuracy
        train_accuracy = np.mean(
            np.argmax(training_probs, axis=1) == y_train
        ) * 100

        train_accuracy_history.append(
            float(train_accuracy)
        )

        # Calculate test accuracy
        test_accuracy = calculate_accuracy(
            X_test, y_test, params
        )

        test_accuracy_history.append(
            test_accuracy
        )

        if (epoch + 1) % 10 == 0:

            print(
                f"{name:8s} "
                f"Epoch {epoch + 1:3d} | "
                f"Loss {loss:.4f} | "
                f"Test accuracy {test_accuracy:.2f}%"
            )

    return {
        "params": params,
        "loss": loss_history,
        "train_accuracy": train_accuracy_history,
        "test_accuracy": test_accuracy_history,
        "epoch_times": epoch_times
    }


# STEP 8: Generate TSP Route Using MLP

def generate_mlp_route(matrix, params, start_city=0):

    n = len(matrix)
    max_distance = float(np.max(matrix))

    route = [start_city]
    visited = {start_city}
    current = start_city

    while len(visited) < n:

        # Current city features
        current_vector = np.zeros(n)
        current_vector[current] = 1

        # Visited city features
        visited_vector = np.zeros(n)

        for city in visited:
            visited_vector[city] = 1

        # Distance features
        distance_vector = matrix[current] / max_distance

        features = np.concatenate([
            current_vector,
            visited_vector,
            distance_vector
        ])

        X_input = features.reshape(1, -1)

        # MLP prediction
        probabilities = forward_propagation(
            X_input, *params
        )[3][0].copy()

        # Exclude visited cities
        probabilities[list(visited)] = -np.inf

        # Choose unvisited city
        next_city = int(
            np.argmax(probabilities)
        )

        route.append(next_city)
        visited.add(next_city)

        current = next_city

    # Return to starting city
    route.append(start_city)

    return route, route_distance(matrix, route)


# STEP 9: Save Results and Generate Graphs

def save_results(results):

    summary_file = DATA_DIR / "optimizer_results.csv"
    history_file = DATA_DIR / "optimizer_epoch_history.csv"

    # Save final optimizer results
    with summary_file.open("w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Optimizer",
            "Learning rate",
            "Train accuracy (%)",
            "Test accuracy (%)",
            "Final training loss",
            "Total training time (s)",
            "Average time per epoch (s)"
        ])

        for name, result in results.items():

            times = result["epoch_times"]

            writer.writerow([
                name,
                LEARNING_RATES[name],
                result["train_accuracy"][-1],
                result["test_accuracy"][-1],
                result["loss"][-1],
                sum(times),
                np.mean(times)
            ])

    # Save per-epoch results
    with history_file.open("w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Optimizer",
            "Epoch",
            "Training loss",
            "Train accuracy (%)",
            "Test accuracy (%)",
            "Training time (s)"
        ])

        for name, result in results.items():

            for epoch in range(EPOCHS):

                writer.writerow([
                    name,
                    epoch + 1,
                    result["loss"][epoch],
                    result["train_accuracy"][epoch],
                    result["test_accuracy"][epoch],
                    result["epoch_times"][epoch]
                ])

    names = list(results)

    # Graphs 1, 2, 3
    plot_bars = [
        (
            "test_accuracy_comparison.png",
            "Optimizer Test Accuracy Comparison",
            "Test Accuracy (%)",
            [
                results[n]["test_accuracy"][-1]
                for n in names
            ]
        ),
        (
            "training_loss_comparison.png",
            "Final Training Loss Comparison",
            "Training Loss",
            [
                results[n]["loss"][-1]
                for n in names
            ]
        ),
        (
            "training_time_comparison.png",
            "Optimizer Training Time Comparison",
            "Total Training Time (seconds)",
            [
                sum(results[n]["epoch_times"])
                for n in names
            ]
        )
    ]

    for filename, title, ylabel, values in plot_bars:

        plt.figure(figsize=(9, 5))

        plt.bar(names, values)

        plt.title(title)
        plt.xlabel("Optimizer")
        plt.ylabel(ylabel)

        if "accuracy" in filename:
            plt.ylim(0, 105)

        plt.tight_layout()
        plt.savefig(DATA_DIR / filename, dpi=150)
        plt.close()

    # Graphs 4, 5
    plots = [
        (
            "loss_vs_epochs.png",
            "Training Loss vs Epochs",
            "Training Loss",
            "loss"
        ),
        (
            "accuracy_vs_epochs.png",
            "Test Accuracy vs Epochs",
            "Test Accuracy (%)",
            "test_accuracy"
        )
    ]

    for filename, title, ylabel, key in plots:

        plt.figure(figsize=(10, 6))

        for name, result in results.items():

            plt.plot(
                range(1, EPOCHS + 1),
                result[key],
                label=name
            )

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)

        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(DATA_DIR / filename, dpi=150)
        plt.close()

    print("\nSaved results and five PNG graphs.")


# STEP 10: Main Program

def main():

    # Load and validate dataset
    matrix = load_distances(CSV_FILE)

    n = len(matrix)

    print("\nDataset Information")
    print("Dataset shape:", matrix.shape)
    print("Dataset validation: Passed")

    # Nearest Neighbor TSP
    nn_route, nn_distance = nearest_neighbor(
        matrix, start_city=0
    )

    print("\nNearest Neighbor Results")
    print("Route:", nn_route)
    print("Total distance:", round(nn_distance, 2))

    # Training and testing datasets
    X_train, y_train, X_test, y_test = prepare_dataset(
        matrix
    )

    print("\nDataset Preparation")
    print("Training shape:", X_train.shape, y_train.shape)
    print("Testing shape:", X_test.shape, y_test.shape)

    # Initialize MLP
    initial_params = initialize_mlp(
        X_train.shape[1], n
    )

    print("\nMLP Architecture")
    print(
        X_train.shape[1],
        "->",
        HIDDEN_SIZE,
        "->",
        n
    )

    parameter_count = sum(
        p.size for p in initial_params
    )

    print("Trainable parameters:", parameter_count)

    # Train all five optimizers
    results = {}

    for name in LEARNING_RATES:

        results[name] = train_optimizer(
            name,
            initial_params,
            X_train,
            y_train,
            X_test,
            y_test
        )

    # Final comparison
    print("\nFINAL OPTIMIZER COMPARISON")

    print(
        f"{'Optimizer':10s} "
        f"{'Train %':>9s} "
        f"{'Test %':>9s} "
        f"{'Loss':>10s} "
        f"{'Total s':>10s} "
        f"{'s/epoch':>10s}"
    )

    for name, result in results.items():

        times = result["epoch_times"]

        print(
            f"{name:10s} "
            f"{result['train_accuracy'][-1]:9.2f} "
            f"{result['test_accuracy'][-1]:9.2f} "
            f"{result['loss'][-1]:10.4f} "
            f"{sum(times):10.2f} "
            f"{np.mean(times):10.4f}"
        )

    # Save results and graphs
    save_results(results)

    # Generate complete route using Momentum
    chosen = "Momentum"

    mlp_route, mlp_distance = generate_mlp_route(
        matrix,
        results[chosen]["params"],
        start_city=0
    )

    print("\nMLP ROUTE VALIDATION")

    print("Chosen optimizer:", chosen)
    print("Unique cities:", len(set(mlp_route)))
    print("Route length:", len(mlp_route))

    print(
        "Returned to start:",
        mlp_route[0] == mlp_route[-1]
    )

    print(
        "Same route as Nearest Neighbor:",
        mlp_route == nn_route
    )

    print(
        "Nearest Neighbor distance:",
        round(nn_distance, 2)
    )

    print(
        "MLP distance:",
        round(mlp_distance, 2)
    )

    print(
        "Distance difference:",
        round(mlp_distance - nn_distance, 2)
    )

    # Big-O complexity
    d = X_train.shape[1]
    h = HIDDEN_SIZE
    c = n

    print("\nCOMPLEXITY OVERVIEW")

    print(
        "Forward/backward per example: O(d*h + h*c)"
    )

    print(
        "Optimizer update per example: O(P), P =",
        parameter_count
    )

    print("Nearest Neighbor TSP: O(n^2)")

    print(
        "MLP tour inference: O(n*(d*h + h*c + n))"
    )


if __name__ == "__main__":
    main()
