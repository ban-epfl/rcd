"""Comparison of RSL-D and ROL-HC on dense random graphs.

With this many samples, ROL-HC is slightly more accurate on average, but not for every graph.
"""

import time
from functools import partial

import networkx as nx
import numpy as np

from rcd import rol_hc, rsl_d
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges

np.random.seed(1)
n = 12
num_graphs = 5

algorithms = {
    "RSL-D": rsl_d.learn_and_get_skeleton,
    "ROL-HC": partial(rol_hc.learn_and_get_skeleton, max_iters=10, max_swaps=5),
}
f1_scores = {name: [] for name in algorithms}
durations = {name: [] for name in algorithms}

for _ in range(num_graphs):
    adj_mat = gen_er_dag_adj_mat(n, edge_prob=0.3)
    data = gen_gaussian_data(adj_mat, num_samples=200 * n)
    true_skeleton = nx.from_numpy_array(adj_mat, create_using=nx.Graph)

    for name, learn_and_get_skeleton in algorithms.items():
        start = time.perf_counter()
        learned_skeleton = learn_and_get_skeleton(fisher_z, data)
        durations[name].append(time.perf_counter() - start)
        f1_scores[name].append(f1_score_edges(true_skeleton, learned_skeleton))

print(f"Averages over {num_graphs} graphs:")
for name in algorithms:
    print(f"{name}: F1 {np.mean(f1_scores[name]):.3f}, time {np.mean(durations[name]):.2f} s")
