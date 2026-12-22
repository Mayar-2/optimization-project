
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score


# ==================================================
# PROJECT PATHS AND SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "selected"
RESULTS_DIR = ROOT / "results" / "person3"

TRAIN_FILE = DATA_DIR / "historical_train.csv"
VALIDATION_FILE = DATA_DIR / "historical_validation.csv"

RANDOM_STATE = 42

# Common search space
LOG_C_MIN = -3
LOG_C_MAX = 3

CLASS_WEIGHT_OPTIONS = [0, 1]

# Fixed computational budget
MAX_EVALUATIONS = 50

# Genetic Algorithm settings
POPULATION_SIZE = 10
TOURNAMENT_SIZE = 3
MUTATION_RATE = 0.2

# Particle Swarm Optimization settings
SWARM_SIZE = 10
INERTIA = 0.7
COGNITIVE = 1.5
SOCIAL = 1.5

# Simulated Annealing settings
INITIAL_TEMPERATURE = 1.0
COOLING_RATE = 0.90


# ==================================================
# LOAD DATA
# ==================================================

def load_data():
    """Load historical training and validation datasets."""

    train_df = pd.read_csv(TRAIN_FILE)
    validation_df = pd.read_csv(VALIDATION_FILE)

    if "label" not in train_df.columns:
        raise ValueError("Training data is missing label.")

    if "label" not in validation_df.columns:
        raise ValueError("Validation data is missing label.")

    X_train = train_df.drop(columns=["label"])
    y_train = train_df["label"]

    X_validation = validation_df.drop(columns=["label"])
    y_validation = validation_df["label"]

    if list(X_train.columns) != list(X_validation.columns):
        raise ValueError("Training and validation features do not match.")

    if train_df.isnull().sum().sum() > 0:
        raise ValueError("Training data contains missing values.")

    if validation_df.isnull().sum().sum() > 0:
        raise ValueError("Validation data contains missing values.")

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_validation))
    print("Number of features:", X_train.shape[1])

    return X_train, y_train, X_validation, y_validation


# ==================================================
# SOLUTION DECODING
# ==================================================

def decode_solution(solution):
    """Convert a candidate solution into model parameters."""

    log_c = float(np.clip(solution[0], LOG_C_MIN, LOG_C_MAX))

    class_weight_index = int(np.clip(round(solution[1]), 0, 1))

    C = 10 ** log_c

    class_weight = (
        None if class_weight_index == 0 else "balanced"
    )

    return C, class_weight


# ==================================================
# OBJECTIVE FUNCTION
# ==================================================

def objective_function(
    solution,
    X_train,
    y_train,
    X_validation,
    y_validation
):
    """
    Minimize 1 - validation Macro F1.
    Also calculate validation accuracy.
    """

    C, class_weight = decode_solution(solution)

    model = LogisticRegression(
        C=C,
        class_weight=class_weight,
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

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    objective = 1 - macro_f1

    return objective, accuracy


# ==================================================
# CONVERGENCE HISTORY
# ==================================================

def record_history(history, algorithm, evaluation, best_fitness):

    history.append({
        "Algorithm": algorithm,
        "Evaluation": evaluation,
        "Best_Objective": best_fitness,
        "Best_Macro_F1": 1 - best_fitness
    })


# ==================================================
# GENETIC ALGORITHM
# ==================================================

def create_individual():

    return [
        random.uniform(LOG_C_MIN, LOG_C_MAX),
        random.choice(CLASS_WEIGHT_OPTIONS)
    ]


def tournament_selection(population, fitness_values):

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

    child_log_c = (parent1[0] + parent2[0]) / 2

    child_weight = random.choice([
        parent1[1],
        parent2[1]
    ])

    return [child_log_c, child_weight]


def mutate(individual):

    if random.random() < MUTATION_RATE:

        individual[0] += random.gauss(0, 0.5)

        individual[0] = np.clip(
            individual[0],
            LOG_C_MIN,
            LOG_C_MAX
        )

    if random.random() < MUTATION_RATE:

        individual[1] = 1 - individual[1]

    return individual


def run_genetic_algorithm(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    random.seed(RANDOM_STATE)

    population = [
        create_individual()
        for _ in range(POPULATION_SIZE)
    ]

    best_solution = None
    best_fitness = float("inf")
    best_accuracy = 0.0

    history = []
    evaluation_count = 0

    start_time = time.perf_counter()

    while evaluation_count < MAX_EVALUATIONS:

        fitness_values = []

        for individual in population:

            if evaluation_count >= MAX_EVALUATIONS:
                break

            fitness, accuracy = objective_function(
                individual,
                X_train,
                y_train,
                X_validation,
                y_validation
            )

            evaluation_count += 1
            fitness_values.append(fitness)

            if fitness < best_fitness:

                best_fitness = fitness
                best_solution = individual.copy()
                best_accuracy = accuracy

            record_history(
                history,
                "GA",
                evaluation_count,
                best_fitness
            )

        if evaluation_count < MAX_EVALUATIONS:

            new_population = [best_solution.copy()]

            while len(new_population) < POPULATION_SIZE:

                parent1 = tournament_selection(
                    population,
                    fitness_values
                )

                parent2 = tournament_selection(
                    population,
                    fitness_values
                )

                child = crossover(parent1, parent2)
                child = mutate(child)

                new_population.append(child)

            population = new_population

    execution_time = time.perf_counter() - start_time

    return (
        best_solution,
        best_fitness,
        best_accuracy,
        history,
        execution_time
    )


# ==================================================
# PARTICLE SWARM OPTIMIZATION
# ==================================================

def run_pso(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    np.random.seed(RANDOM_STATE)

    positions = np.column_stack([
        np.random.uniform(
            LOG_C_MIN,
            LOG_C_MAX,
            SWARM_SIZE
        ),
        np.random.randint(0, 2, SWARM_SIZE)
    ]).astype(float)

    velocities = np.random.uniform(
        -0.5,
        0.5,
        (SWARM_SIZE, 2)
    )

    personal_best_positions = positions.copy()

    personal_best_fitness = np.full(
        SWARM_SIZE,
        np.inf
    )

    global_best_position = None
    global_best_fitness = float("inf")
    global_best_accuracy = 0.0

    history = []
    evaluation_count = 0

    start_time = time.perf_counter()

    while evaluation_count < MAX_EVALUATIONS:

        for i in range(SWARM_SIZE):

            if evaluation_count >= MAX_EVALUATIONS:
                break

            fitness, accuracy = objective_function(
                positions[i],
                X_train,
                y_train,
                X_validation,
                y_validation
            )

            evaluation_count += 1

            if fitness < personal_best_fitness[i]:

                personal_best_fitness[i] = fitness
                personal_best_positions[i] = positions[i].copy()

            if fitness < global_best_fitness:

                global_best_fitness = fitness
                global_best_position = positions[i].copy()
                global_best_accuracy = accuracy

            record_history(
                history,
                "PSO",
                evaluation_count,
                global_best_fitness
            )

        if evaluation_count < MAX_EVALUATIONS:

            r1 = np.random.random((SWARM_SIZE, 2))
            r2 = np.random.random((SWARM_SIZE, 2))

            velocities = (
                INERTIA * velocities
                + COGNITIVE * r1 * (
                    personal_best_positions - positions
                )
                + SOCIAL * r2 * (
                    global_best_position - positions
                )
            )

            positions += velocities

            positions[:, 0] = np.clip(
                positions[:, 0],
                LOG_C_MIN,
                LOG_C_MAX
            )

            positions[:, 1] = np.clip(
                np.rint(positions[:, 1]),
                0,
                1
            )

    execution_time = time.perf_counter() - start_time

    return (
        global_best_position,
        global_best_fitness,
        global_best_accuracy,
        history,
        execution_time
    )


# ==================================================
# SIMULATED ANNEALING
# ==================================================

def run_simulated_annealing(
    X_train,
    y_train,
    X_validation,
    y_validation
):

    random.seed(RANDOM_STATE)

    start_time = time.perf_counter()

    current_solution = [
        random.uniform(LOG_C_MIN, LOG_C_MAX),
        random.choice(CLASS_WEIGHT_OPTIONS)
    ]

    current_fitness, current_accuracy = objective_function(
        current_solution,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    evaluation_count = 1

    best_solution = current_solution.copy()
    best_fitness = current_fitness
    best_accuracy = current_accuracy

    temperature = INITIAL_TEMPERATURE

    history = []

    record_history(
        history,
        "SA",
        evaluation_count,
        best_fitness
    )

    while evaluation_count < MAX_EVALUATIONS:

        new_solution = current_solution.copy()

        new_solution[0] += random.gauss(0, 0.5)

        new_solution[0] = np.clip(
            new_solution[0],
            LOG_C_MIN,
            LOG_C_MAX
        )

        if random.random() < 0.3:

            new_solution[1] = 1 - new_solution[1]

        new_fitness, new_accuracy = objective_function(
            new_solution,
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        evaluation_count += 1

        difference = new_fitness - current_fitness

        if difference < 0:

            current_solution = new_solution
            current_fitness = new_fitness
            current_accuracy = new_accuracy

        elif random.random() < np.exp(
            -difference / temperature
        ):

            current_solution = new_solution
            current_fitness = new_fitness
            current_accuracy = new_accuracy

        if new_fitness < best_fitness:

            best_fitness = new_fitness
            best_solution = new_solution.copy()
            best_accuracy = new_accuracy

        record_history(
            history,
            "SA",
            evaluation_count,
            best_fitness
        )

        temperature *= COOLING_RATE

    execution_time = time.perf_counter() - start_time

    return (
        best_solution,
        best_fitness,
        best_accuracy,
        history,
        execution_time
    )


# ==================================================
# MAIN COMPARISON
# ==================================================

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_validation, y_validation = load_data()

    all_results = []
    all_histories = []

    algorithms = [
        ("GA", run_genetic_algorithm),
        ("PSO", run_pso),
        ("SA", run_simulated_annealing)
    ]

    for algorithm_name, algorithm_function in algorithms:

        print(f"\nRunning {algorithm_name}...")

        (
            best_solution,
            best_fitness,
            best_accuracy,
            history,
            execution_time
        ) = algorithm_function(
            X_train,
            y_train,
            X_validation,
            y_validation
        )

        if len(history) != MAX_EVALUATIONS:

            raise RuntimeError(
                f"{algorithm_name} did not use exactly "
                f"{MAX_EVALUATIONS} evaluations."
            )

        best_C, best_weight = decode_solution(best_solution)

        best_macro_f1 = 1 - best_fitness

        all_results.append({
            "Algorithm": algorithm_name,
            "Evaluations": len(history),
            "Best_C": best_C,
            "Best_class_weight": best_weight,
            "Best_Objective": best_fitness,
            "Validation_Macro_F1": best_macro_f1,
            "Validation_Accuracy": best_accuracy,
            "Execution_Time": execution_time
        })

        all_histories.extend(history)

        print("Evaluations:", len(history))
        print("Best C:", best_C)
        print("Best class_weight:", best_weight)
        print(
            "Best Validation Macro F1:",
            round(best_macro_f1, 4)
        )
        print(
            "Best Validation Accuracy:",
            round(best_accuracy, 4)
        )
        print(
            "Execution Time:",
            round(execution_time, 4),
            "seconds"
        )

    results_df = pd.DataFrame(all_results)
    history_df = pd.DataFrame(all_histories)

    results_path = (
        RESULTS_DIR / "metaheuristics_comparison.csv"
    )

    history_path = (
        RESULTS_DIR / "metaheuristics_convergence_history.csv"
    )

    results_df.to_csv(results_path, index=False)
    history_df.to_csv(history_path, index=False)

    print("\nFINAL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nResults saved:")
    print(results_path)
    print(history_path)


if __name__ == "__main__":
    main()
