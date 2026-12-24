"""All algorithms, with the arguments that they need besides the CI test and the data."""

from functools import partial

from rcd import l_marvel, marvel, rol_hc, rsl_d, rsl_w

CPDAG_ALGORITHMS = {
    "rsl_d": (rsl_d, {}),
    "rsl_w": (rsl_w, {"clique_num": 3}),
    "marvel": (marvel, {}),
    "rol_hc": (rol_hc, {"max_iters": 5, "max_swaps": 3}),
}
ALGORITHMS = CPDAG_ALGORITHMS | {"l_marvel": (l_marvel, {})}
SKELETON_LEARNERS = {
    name: partial(module.learn_and_get_skeleton, **arguments) for name, (module, arguments) in ALGORITHMS.items()
}
