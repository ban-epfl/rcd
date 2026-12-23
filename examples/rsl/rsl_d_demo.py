"""RSL-D on a sparse random graph with 100 variables."""

import time

import networkx as nx
import numpy as np

from rcd import rsl_d
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges

np.random.seed(2308)
n = 100
adj_mat = gen_er_dag_adj_mat(n, edge_prob=np.log(n) / n)
data = gen_gaussian_data(adj_mat, num_samples=20 * n)

cond_set_sizes = []


def ci_test(x, y, cond_set, data):
    """Fisher's z-test that also keeps track of how it is used."""

    cond_set_sizes.append(len(cond_set))
    return fisher_z(x, y, cond_set, data, significance_level=0.01)


start = time.perf_counter()
learned_skeleton = rsl_d.learn_and_get_skeleton(ci_test, data)
duration = time.perf_counter() - start

true_skeleton = nx.from_numpy_array(adj_mat, create_using=nx.Graph)
precision, recall, f1 = f1_score_edges(true_skeleton, learned_skeleton, return_only_f1=False)
print(f"Precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")
print(f"{len(cond_set_sizes)} CI tests in {duration:.1f} s, given {np.mean(cond_set_sizes):.1f} variables on average")
