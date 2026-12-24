"""L-MARVEL on random graphs with latent variables."""

from functools import partial

import networkx as nx
import numpy as np

from rcd import l_marvel
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_er_dag_adj_mat, gen_gaussian_data
from rcd.utilities.pag import dag_to_mag, mag_to_pag
from rcd.utilities.utils import f1_score_edges

np.random.seed(2308)
observed, num_latent = range(12), 4
ci_test = partial(fisher_z, significance_level=0.001)

for i in range(3):
    adj_mat = gen_er_dag_adj_mat(len(observed) + num_latent, edge_prob=0.15)
    data = gen_gaussian_data(adj_mat, num_samples=5000)

    # the algorithm only gets to see the observed variables
    learned_pag = l_marvel.learn_and_get_pag(ci_test, data.iloc[:, observed])

    true_mag = dag_to_mag(nx.from_numpy_array(adj_mat, create_using=nx.DiGraph), observed)
    true_pag = mag_to_pag(true_mag)
    precision, recall, f1 = f1_score_edges(true_pag, learned_pag, return_only_f1=False)
    print(f"Graph {i}: precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")

    correct_marks = set(learned_pag.edges(data="mark")) & set(true_pag.edges(data="mark"))
    print(f"  {len(correct_marks)} of {true_pag.number_of_edges()} marks are correct")

    # these are causes for sure (if the CI tests are right), even though there are latent variables
    print("  causes:", ", ".join(f"{a} of {b}" for a, b in learned_pag.edges if learned_pag[b][a]["mark"] == "-"))
