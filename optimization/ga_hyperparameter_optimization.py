
"""
Person 3 - Part 3
Task 9: Genetic Algorithm Hyperparameter Optimization

Optimize Logistic Regression hyperparameters
using a Genetic Algorithm (GA).
"""

import time
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


# Define project directories
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "selected"
RESULTS_DIR = ROOT / "results" / "person3"
MODELS_DIR = ROOT / "models"


# Define dataset paths
TRAIN_FILE = DATA_DIR / "historical_train.csv"
VALIDATION_FILE = DATA_DIR / "historical_validation.csv"


# Reproducibility
RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)



def load_data():
    """
    Load historical training and validation datasets.
    """

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    # Check required label column
    if "label" not in train.columns:
        raise ValueError("Training data is missing label.")

    if "label" not in validation.columns:
        raise ValueError("Validation data is missing label.")

    # Separate features and target
    X_train = train.drop(columns=["label"])
    y_train = train["label"]

    X_validation = validation.drop(columns=["label"])
    y_validation = validation["label"]

    # Check dataset consistency
    if list(X_train.columns) != list(X_validation.columns):
        raise ValueError("Training and validation features do not match.")

    if train.isnull().sum().sum() > 0:
        raise ValueError("Training data contains missing values.")

    if validation.isnull().sum().sum() > 0:
        raise ValueError("Validation data contains missing values.")

    return X_train, y_train, X_validation, y_validation


# Genetic Algorithm settings
POPULATION_SIZE = 10
GENERATIONS = 5
MUTATION_RATE = 0.2
TOURNAMENT_SIZE = 3


def create_individual():
    """
    Create one candidate solution.

    Chromosome:
    [log10(C), class_weight]
    """

    log_c = random.uniform(-3, 3)

    class_weight = random.choice([0, 1])

    return [log_c, class_weight]


def decode_individual(individual):
    """
    Convert chromosome into Logistic Regression parameters.
    """

    C = 10 ** individual[0]

    if individual[1] == 0:
        weight = None
    else:
        weight = "balanced"

    return C, weight


def fitness_function(individual, X_train, y_train, X_validation, y_validation):
    """
    Evaluate a candidate using validation Macro F1.

    Objective:
    Minimize 1 - Macro F1.
    """

    C, weight = decode_individual(individual)

    model = LogisticRegression(
        C=C,
        class_weight=weight,
        solver="lbfgs",
        max_iter=3000,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
        zero_division=0
    )

    objective = 1 - macro_f1

    return objective


def selection(population, fitness_values):
    """
    Select a parent using tournament selection.
    Lower fitness is better.
    """

    selected_indices = random.sample(
        range(len(population)),
        TOURNAMENT_SIZE
    )

    best_index = min(
        selected_indices,
        key=lambda i: fitness_values[i]
    )

    return population[best_index].copy()


def crossover(parent1, parent2):
    """
    Combine two parents to create a new child.
    """

    # Average the log10(C) values
    child_log_c = (parent1[0] + parent2[0]) / 2

    # Randomly inherit class_weight from one parent
    child_weight = random.choice([
        parent1[1],
        parent2[1]
    ])

    return [child_log_c, child_weight]


def mutation(individual):
    """
    Randomly modify chromosome values.
    """

    # Mutate log10(C)
    if random.random() < MUTATION_RATE:
        individual[0] += random.gauss(0, 0.5)

        # Keep log10(C) within [-3, 3]
        individual[0] = max(
            -3,
            min(3, individual[0])
        )

    # Mutate class_weight
    if random.random() < MUTATION_RATE:
        individual[1] = 1 - individual[1]

    return individual



def run_genetic_algorithm(X_train, y_train, X_validation, y_validation):
    """
    Run Genetic Algorithm to optimize Logistic Regression.
    """

    start_time = time.perf_counter()

    # Create initial population
    population = [
        create_individual()
        for _ in range(POPULATION_SIZE)
    ]

    best_individual = None
    best_fitness = float("inf")

    history = []

    # Evolution process
    for generation in range(GENERATIONS):

        fitness_values = [
            fitness_function(
                individual,
                X_train,
                y_train,
                X_validation,
                y_validation
            )
            for individual in population
        ]

        # Find best individual in current generation
        generation_best_index = min(
            range(len(population)),
            key=lambda i: fitness_values[i]
        )

        generation_best_fitness = fitness_values[generation_best_index]

        # Update global best solution
        if generation_best_fitness < best_fitness:
            best_fitness = generation_best_fitness
            best_individual = population[generation_best_index].copy()

        history.append({
            "Generation": generation + 1,
            "Best_Fitness": best_fitness,
            "Validation_Macro_F1": 1 - best_fitness
        })

        print(
            f"Generation {generation + 1}/{GENERATIONS} "
            f"- Best Macro F1: {1 - best_fitness:.4f}"
        )

        # Create next generation
        new_population = [best_individual.copy()]

        while len(new_population) < POPULATION_SIZE:

            parent1 = selection(population, fitness_values)
            parent2 = selection(population, fitness_values)

            child = crossover(parent1, parent2)
            child = mutation(child)

            new_population.append(child)

        population = new_population

    execution_time = time.perf_counter() - start_time

    return best_individual, best_fitness, history, execution_time


def main():

    # Create output directories
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("GENETIC ALGORITHM - HYPERPARAMETER OPTIMIZATION")
    print("=" * 55)

    # Load datasets
    X_train, y_train, X_validation, y_validation = load_data()

    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Number of features:", X_train.shape[1])

    # Run Genetic Algorithm
    best_individual, best_fitness, history, execution_time = (
        run_genetic_algorithm(
            X_train,
            y_train,
            X_validation,
            y_validation
        )
    )

    # Decode best hyperparameters
    best_C, best_weight = decode_individual(best_individual)

    best_macro_f1 = 1 - best_fitness

    print("\nOPTIMIZATION RESULTS")
    print("Best C:", best_C)
    print("Best class_weight:", best_weight)
    print("Best Validation Macro F1:", round(best_macro_f1, 4))
    print("Best Objective:", round(best_fitness, 6))
    print("Execution Time:", round(execution_time, 4), "seconds")

    # Train optimized model
    optimized_model = LogisticRegression(
        C=best_C,
        class_weight=best_weight,
        solver="lbfgs",
        max_iter=3000,
        random_state=RANDOM_STATE
    )

    optimized_model.fit(X_train, y_train)

    # Save optimized model
    import joblib

    model_path = MODELS_DIR / "person3_optimized_logistic_regression.joblib"
    joblib.dump(optimized_model, model_path)

    # Save optimization history
    history_df = pd.DataFrame(history)
    history_path = RESULTS_DIR / "ga_optimization_history.csv"
    history_df.to_csv(history_path, index=False)

    # Save best hyperparameters
    parameters_df = pd.DataFrame([{
        "Algorithm": "Genetic Algorithm",
        "Model": "Logistic Regression",
        "C": best_C,
        "class_weight": best_weight,
        "Validation_Macro_F1": best_macro_f1,
        "Objective": best_fitness,
        "Execution_Time": execution_time
    }])

    parameters_path = RESULTS_DIR / "ga_best_parameters.csv"
    parameters_df.to_csv(parameters_path, index=False)

    print("\nFiles saved successfully:")
    print("Optimized model:", model_path)
    print("Optimization history:", history_path)
    print("Best parameters:", parameters_path)


if __name__ == "__main__":
    main()
