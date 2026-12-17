import numpy as np
import pandas as pd
from literati import LiteratiClassifier
from plot_tree import plot_literati_tree

# Experiment settings
N_TRAIN = 200
N_TEST = 2000
SEED = 42
SCALE = 100
TIME_LIMIT = 60

rng = np.random.default_rng(SEED)


# 1. Generate synthetic data
def generate_data(n):
    X = rng.uniform(0, 1, size=(n, 1))
    x = X[:, 0]

    cost_a = np.full(n, 0.4)
    cost_b = (x - 0.5) ** 2 + 0.3

    costs = np.column_stack([cost_a, cost_b])

    return X, costs


X_train, costs_train = generate_data(N_TRAIN)
X_test, costs_test = generate_data(N_TEST)


# 2. Convert prescriptive costs to weighted classification
y_train = np.argmin(costs_train, axis=1)

weights = np.abs(
    costs_train[:, 0] - costs_train[:, 1]
)

counts = np.rint(weights * SCALE).astype(int)

indices = np.repeat(np.arange(N_TRAIN), counts)

X_weighted = X_train[indices]
y_weighted = y_train[indices]

print("Original training samples:", N_TRAIN)
print("Weighted training samples:", len(indices))


# 3. Evaluate a treatment policy
results = []


def evaluate(name, actions, depth=None, optimal=None):
    actions = np.asarray(actions, dtype=int)

    selected_costs = costs_test[
        np.arange(N_TEST), actions
    ]

    oracle_costs = costs_test.min(axis=1)
    oracle_actions = costs_test.argmin(axis=1)

    results.append({
        "Model": name,
        "Mean cost": selected_costs.mean(),
        "Regret": (selected_costs - oracle_costs).mean(),
        "Policy accuracy": np.mean(actions == oracle_actions),
        "Depth": depth,
        "Optimal search": optimal
    })


# 4. Evaluate baseline policies
evaluate("Always A", np.zeros(N_TEST))
evaluate("Always B", np.ones(N_TEST))

evaluate(
    "Oracle",
    costs_test.argmin(axis=1)
)


# 5. Train Literati models
for depth, order in [(1, 1), (1, 3), (2, 1), (2, 3)]:

    name = f"Literati D={depth}, O={order}"

    print(f"\nTraining {name}...")

    model = LiteratiClassifier(
        max_depth=depth,
        max_order=order,
        lambda_=0.0,
        alpha_=0.0,
        time_limit=TIME_LIMIT,
        random_state=SEED
    )

    model.fit(
        X_weighted,
        y_weighted,
        feature_dict={"x": [0]}
    )

    actions = model.predict(X_test)

    evaluate(
        name,
        actions,
        depth=model.get_depth(),
        optimal=model.is_solved()
    )

    fig = plot_literati_tree(
        model,
        class_names=["Action A", "Action B"],
        title=name
    )

    fig.savefig(
        f"prescriptive_d{depth}_o{order}.png",
        dpi=150,
        bbox_inches="tight"
    )


# 6. Display and save results
results_df = pd.DataFrame(results)

print("\nExperiment results:")
print(results_df.to_string(index=False))

results_df.to_csv(
    "prescriptive_results.csv",
    index=False
)
