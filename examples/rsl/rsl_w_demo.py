"""RSL-W on a small random graph, with a plot of the true and the learned skeleton."""

from functools import partial

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt

from rcd import rsl_w
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges, get_clique_number

np.random.seed(2308)
n = 10
adj_mat = gen_er_dag_adj_mat(n, edge_prob=0.3)
data = gen_gaussian_data(adj_mat, num_samples=5000)
true_skeleton = nx.from_numpy_array(adj_mat, create_using=nx.Graph)

# RSL-W needs an upper bound on the clique number. Here we know the true graph, so we can compute it.
clique_num = get_clique_number(true_skeleton)
ci_test = partial(fisher_z, significance_level=0.001)
learned_skeleton = rsl_w.learn_and_get_skeleton(ci_test, data, clique_num)

precision, recall, f1 = f1_score_edges(true_skeleton, learned_skeleton, return_only_f1=False)
print(f"Clique number {clique_num}")
print(f"Precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")

positions = nx.circular_layout(true_skeleton)
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
for ax, title, skeleton in zip(axes, ["True skeleton", "Learned skeleton"], [true_skeleton, learned_skeleton]):
    nx.draw(skeleton, positions, ax=ax, with_labels=True, node_color="lightsteelblue", edge_color="dimgray")
    ax.set_title(title)
plt.show()
