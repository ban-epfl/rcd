"""L-MARVEL on random graphs with latent variables."""

from functools import partial
from itertools import combinations

import networkx as nx
import numpy as np

from rcd import l_marvel
from rcd.utilities.ci_tests import fisher_z, is_d_separated
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.utils import f1_score_edges


def get_true_skeleton(adj_mat, num_observed):
    """Return the skeleton over the first ``num_observed`` variables when all others are latent.

    Two variables are neighbors if no set of observed variables separates them. If there is such a set, then their
    observed ancestors are one too.
    """

    dag = nx.from_numpy_array(adj_mat, create_using=nx.DiGraph)
    skeleton = nx.empty_graph(num_observed)
    for x, y in combinations(range(num_observed), 2):
        ancestors = (nx.ancestors(dag, x) | nx.ancestors(dag, y)) - {x, y}
        if not is_d_separated(dag, x, y, ancestors & set(range(num_observed))):
            skeleton.add_edge(x, y)
    return skeleton


np.random.seed(2308)
num_observed, num_latent = 12, 4
ci_test = partial(fisher_z, significance_level=0.001)

for i in range(3):
    adj_mat = gen_er_dag_adj_mat(num_observed + num_latent, edge_prob=0.15)
    data = gen_gaussian_data(adj_mat, num_samples=5000)

    # the algorithm only gets to see the observed variables
    learned_skeleton = l_marvel.learn_and_get_skeleton(ci_test, data.iloc[:, :num_observed])

    true_skeleton = get_true_skeleton(adj_mat, num_observed)
    precision, recall, f1 = f1_score_edges(true_skeleton, learned_skeleton, return_only_f1=False)
    print(f"Graph {i}: precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")
