"""Data with numbers, categories and curved effects, for which the CI test is chosen automatically."""

import networkx as nx
import numpy as np
import pandas as pd

from rcd import rsl_d
from rcd.utilities.utils import f1_score_edges

rng = np.random.default_rng(2308)
n = 2000

# invented data in which we know what causes what
age = rng.uniform(20, 80, n)
city = rng.choice(["Geneva", "Lausanne", "Zurich"], n)
smoker = np.where(rng.random(n) < 1 / (1 + np.exp((age - 45) / 10)), "yes", "no")
income = np.exp(11 - ((age - 50) / 30) ** 2 + 0.5 * (city == "Zurich") + 0.3 * rng.normal(size=n))
rent = 500 + 0.02 * income + 300 * rng.exponential(size=n)
blood_pressure = 110 + ((age - 20) / 10) ** 2 + 10 * (smoker == "yes") + 8 * rng.normal(size=n)
true_edges = [
    ("age", "smoker"),
    ("age", "income"),
    ("city", "income"),
    ("income", "rent"),
    ("age", "blood pressure"),
    ("smoker", "blood pressure"),
]

data = pd.DataFrame(
    {"age": age, "city": city, "smoker": smoker, "income": income, "rent": rent, "blood pressure": blood_pressure}
)
skeleton = rsl_d.learn_and_get_skeleton("auto", data)
skeleton = nx.relabel_nodes(skeleton, dict(enumerate(data.columns)))

for x, y in skeleton.edges:
    print(f"{x} - {y}")
print(f"F1 {f1_score_edges(nx.Graph(true_edges), skeleton):.2f}")
