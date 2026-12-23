"""Edge directions on a small graph with named variables, with RSL-D."""

import networkx as nx
import numpy as np

from rcd import rsl_d
from rcd.utilities.ci_tests import fisher_z
from rcd.utilities.data_graph_generation import gen_gaussian_data
from rcd.utilities.orientation import dag_to_cpdag
from rcd.utilities.utils import f1_score_edges

edges = [("season", "sprinkler"), ("season", "rain"), ("sprinkler", "wet"), ("rain", "wet"), ("wet", "slippery")]
dag = nx.DiGraph(edges)
names = list(dag)

np.random.seed(2308)
data = gen_gaussian_data(nx.to_numpy_array(dag), num_samples=1000)
data.columns = names

cpdag = rsl_d.learn_and_get_cpdag(fisher_z, data)
cpdag = nx.relabel_nodes(cpdag, dict(enumerate(names)))

print("The data determine the direction of these edges:")
for a, b in cpdag.edges:
    if not cpdag.has_edge(b, a):
        print(f"  {a} -> {b}")

print("These edges can have either direction, but season cannot be a common effect of sprinkler and rain:")
for a, b in cpdag.to_undirected(reciprocal=True).edges:
    print(f"  {a} - {b}")

print("Same as the true CPDAG:", set(cpdag.edges) == set(dag_to_cpdag(dag).edges))
print(f"Skeleton F1 {f1_score_edges(dag, cpdag):.3f}")
