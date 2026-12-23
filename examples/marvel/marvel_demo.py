"""MARVEL on random graphs that can have any structure, but no latent variables."""

from functools import partial

import networkx as nx
import numpy as np

from rcd import marvel
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges

np.random.seed(2308)
n = 12
ci_test = partial(fisher_z, significance_level=0.001)

for i in range(3):
    adj_mat = gen_er_dag_adj_mat(n, edge_prob=0.25)
    data = gen_gaussian_data(adj_mat, num_samples=5000)
    learned_skeleton = marvel.learn_and_get_skeleton(ci_test, data)

    true_skeleton = nx.from_numpy_array(adj_mat, create_using=nx.Graph)
    precision, recall, f1 = f1_score_edges(true_skeleton, learned_skeleton, return_only_f1=False)
    print(f"Graph {i}: precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")
