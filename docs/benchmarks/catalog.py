"""The data sets and the tools of the page: which rows of the result tables belong to which data set, and what it is called."""

import math, re

KINDS = ["Numerical", "Categorical", "Mixed", "Hidden causes", "Random graphs"]
CATEGORIES = "asia cancer earthquake survey sachs child insurance water mildew alarm barley hailfinder hepar2 win95pts pathfinder munin1 andes diabetes pigs link munin2 munin3 munin4 munin".split()
LARGE = {"forest": "forest", "cpcs179": "cpcs179", "child10": "Child10", "ins10": "Insurance10", "cpcs360b": "cpcs360b", "alarm10": "Alarm10", "hailf10": "Hailfinder10", "BN_74": "BN_74", "gene": "Gene"}
NAMES = dict(asia="Asia", cancer="Cancer", earthquake="Earthquake", survey="Survey", sachs="Sachs", child="Child", insurance="Insurance", water="Water", mildew="Mildew", alarm="Alarm", barley="Barley",
             hailfinder="Hailfinder", hepar2="HEPAR II", win95pts="Win95pts", pathfinder="Pathfinder", andes="Andes", diabetes="Diabetes", pigs="Pigs", link="Link", munin="Munin", munin1="Munin1", munin2="Munin2",
             munin3="Munin3", munin4="Munin4", ecoli70="ECOLI70", arth150="ARTH150")
NAMES |= {"magic-niab": "MAGIC-NIAB", "magic-irri": "MAGIC-IRRI", "mehra-complete": "Mehra", "healthcare": "Healthcare", "sangiovese": "Sangiovese"}
PAPERS = dict(lingam="LiNGAM paper", dagma="DAGMA paper", boss="BOSS paper", flop="FLOP paper", xges="XGES paper", score="SCORE paper", dicola="DiCoLa paper", fcit="FCIT paper", locals="LoCaLS paper")
MMHC = dict(short="Tsamardinos et al. (2006)", url="https://doi.org/10.1007/s10994-006-6889-7",
            full="Tsamardinos, Brown and Aliferis. The max-min hill-climbing Bayesian network structure learning algorithm. Machine Learning 65, 31–78, 2006.")
PAIN = dict(short="Tu et al. (2019)", url="https://arxiv.org/abs/1906.01732",
            full="Tu, Zhang, Bertilson, Kjellström and Zhang. Neuropathic Pain Diagnosis Simulator for Causal Discovery Algorithm Evaluation. NeurIPS, 2019.")
CITE = dict.fromkeys(("child10", "ins10", "alarm10", "hailf10", "gene"), MMHC) | dict(pain=PAIN)  # no license was found for these: the paper is named next to the graph
RANDOM = "Random graphs with linear effects and Gaussian noise. Edges are spread evenly or concentrated on hubs."


def entry(name, kind, **more):
    return dict(name=name, kind=KINDS.index(kind)) | more


SETS = {}
for k in ("ecoli70", "magic-niab", "magic-irri", "arth150"):
    SETS[k] = entry(NAMES[k], "Numerical")
SETS["causalassembly"] = entry("causalAssembly", "Numerical")
SETS["sergio-100"] = entry("SERGIO, E. coli", "Numerical", source="sergio")
SETS["sergio-400"] = entry("SERGIO, yeast", "Numerical", source="sergio")
for k in ("lingam", "dagma", "flop", "boss", "xges", "score"):
    SETS[k] = entry(PAPERS[k], "Numerical", source={"lingam": "directlingam"}.get(k, k))
SETS["linear-networks"] = entry("Link, Munin, Pigs, linear", "Numerical", about="The edges of four large bnlearn networks (Link, Munin, Munin2, Pigs) with random linear effects and Gaussian noise.", url="https://www.bnlearn.com/bnrepository/")
for k in CATEGORIES:
    SETS[k] = entry(NAMES[k], "Categorical")
for k, name in LARGE.items():
    SETS[k.lower()] = entry(name, "Categorical", source=name.lower())
SETS["pain"] = entry("Neuropathic pain", "Categorical", source="neuropathic-pain")
for k in ("healthcare", "sangiovese", "mehra-complete"):
    SETS[k] = entry(NAMES[k], "Mixed", source=k.replace("-complete", ""))
for k in ("ecoli70", "magic-niab", "magic-irri", "arth150", "win95pts", "hepar2", "andes", "pigs"):
    SETS[k + "-hidden"] = entry(NAMES[k], "Hidden causes", source=k)
for k in ("dicola", "fcit", "locals"):
    SETS[k] = entry(PAPERS[k], "Hidden causes")
for n in (100, 300, 1000):
    SETS[f"random-hidden-{n}"] = entry(f"{n:,} variables, random", "Hidden causes", about=RANDOM + " One in ten variables is hidden.", url="https://en.wikipedia.org/wiki/Erd%C5%91s%E2%80%93R%C3%A9nyi_model")
for n in (100, 300, 1000, 3000, 10000, 20000, 50000):
    SETS[f"random-{n}"] = entry(f"{n:,} variables", "Random graphs", about=RANDOM, url="https://en.wikipedia.org/wiki/Erd%C5%91s%E2%80%93R%C3%A9nyi_model")
for k, text in dict(win95pts="Network for finding the cause of printing problems in Windows 95. Variables are states of the printer, driver and application.",
                    pigs="Animal breeding network by Jensen (1997). The variables are numbered pigs in a pedigree.",
                    gene="Network that Tsamardinos, Brown and Aliferis learned from yeast gene expression data of Spellman et al. (1998).").items():
    for key in (k, k + "-hidden"):
        if key in SETS:
            SETS[key]["about"] = text


def set_of(track, family, setting, n, hidden):
    """The key of the data set in SETS, or None if it is not shown."""
    name = re.sub(r"-N\d+$", "", setting)
    if track == "B":
        if family in ("assembly", "genes", "pain"):
            return {"assembly": "causalassembly", "genes100": "sergio-100", "genes400": "sergio-400", "pain": "pain"}[name]
        return name.lower() + "-hidden" * hidden
    if track == "C":
        return family
    if family == "linear-weak-net":
        return "linear-networks"
    size = int(re.match(r"n(\d+)-", setting)[1])
    return f"random-hidden-{size}" if hidden else f"random-{size}"


NOISE = dict(gauss="Gaussian noise", gumbel="Gumbel noise", exp="exponential noise")


def near(degree):
    return "1 neighbor" if degree == 1 else f"{degree:.2g} neighbors"


def CASE(track, family, setting, rows):
    """(order, words) of one case of a data set, for example (2000, "2,000 rows")."""
    words, end = [], f"{rows:,} rows"
    if track == "B":
        return rows, end
    parts = setting.split("-")
    if family == "linear-weak-net":
        return (rows, parts[0].capitalize() + ", " + end)
    n = next((int(p[1:]) for p in parts if re.fullmatch(r"n\d+", p)), 0)
    degree = next((float(p[1:]) for p in parts if re.fullmatch(r"d[\d.]+", p)), None)
    if track in "DS":
        words = ["hubs" if "-sf" in family else "no hubs", near(degree)]
        words += ["strong effects"] * ("strong" in family) + ["exponential noise"] * ("exponential" in family)
        return (degree, rows, "-sf" in family, len(words)), ", ".join(words + [end])
    if parts[0] in ("alarm", "andes"):
        words.append(parts[0].capitalize())
    if n:
        words.append(f"{n} variables")
    kind = re.match(r"(er|sf|onion)(\d*)$", parts[0])
    if kind and kind[2]:
        degree = 2 * int(kind[2])
    spread = next((float(p[1:]) for p in parts if re.fullmatch(r"s[\d.]+", p)), None)  # LoCaLS paper: neighbors in units of log(n)
    if spread:
        degree = spread * math.log(n)
    if degree:
        words.append(near(degree))
    words += [{"sf": "hubs", "onion": "dependent effects"}[kind[1]]] if kind and kind[1] != "er" else []
    words += [NOISE[p] for p in parts if p in NOISE]
    words += [f"{p[1:]} hidden" for p in parts if re.fullmatch(r"h\d+", p)]
    return (n, degree or 0, len(words)), ", ".join(words + [end])


# Tools

LIBRARIES = {
    "rcd": ["0.4.0", "https://github.com/ban-epfl/rcd"], "andrey": ["andrey-core 0.21.0", "https://pypi.org/project/andrey-core/"], "Tetrad": ["8.0.0 and 7.6.10", "https://github.com/cmu-phil/tetrad"],
    "causal-learn": ["0.1.4.9", "https://github.com/py-why/causal-learn"], "pcalg": ["2.7-12", "https://cran.r-project.org/package=pcalg"], "bnlearn": ["5.2.1", "https://www.bnlearn.com"],
    "pgmpy": ["1.1.2", "https://pgmpy.org"], "whydra": ["0.2.1", "https://pypi.org/project/whydra/"], "flopsearch": ["0.3.0", "https://pypi.org/project/flopsearch/"], "XGES": ["authors' C++", "https://github.com/ANazaret/XGES"],
    "lingam": ["1.13.0", "https://github.com/cdt15/lingam"], "dagma": ["1.1.1", "https://github.com/kevinsbello/dagma"], "notears": ["3.0", "https://github.com/xunzheng/notears"], "dodiscover": ["development version", "https://github.com/py-why/dodiscover"],
    "DiCoLa": ["authors' code", "https://arxiv.org/abs/2605.10651"], "LoCaLS": ["authors' code", "https://arxiv.org/abs/2607.19866"], "avici": ["1.0.7", "https://github.com/larslorch/avici"], "CDFM": ["0.1.0", ""],
    "FoundCause": ["authors' code", ""], "TabCausal": ["1.2", ""]}
ALGORITHMS = dict(pc="PC", pcmax="PC-Max", pcstable="PC", cpc="CPC", pcmaj="PC-Majority", fci="FCI", fciplus="FCI+", rfci="RFCI", gfci="GFCI", bfci="BFCI", graspfci="GRaSP-FCI", fcit="FCIT", ges="GES", fges="fGES", xges="XGES", boss="BOSS", boss20="BOSS",
                  grasp="GRaSP", hc="Hill climbing", tabu="Tabu", h2pc="H2PC", mmhc="MMHC", cam="CAM", score="SCORE", das="DAS", nogam="NoGAM", direct="DirectLiNGAM", ica="ICA-LiNGAM", dagma="DAGMA", notears="NOTEARS",
                  avici="AVICI", cdfm="CDFM", foundcause="FoundCause", tabcausal="TabCausal", plus="DiCoLa+")
VARIANTS = dict(d="", chisq="chi-square", gsq="G-square", bdeu="BDeu", bde="BDe", dbic="BIC", cg="conditional Gaussian", dg="degenerate Gaussian", bf="basis functions", rcot="RCoT", rcit="RCIT", kci="KCI", mlp="neural network", lmarvel="with L-MARVEL", fci="with FCI", m="mixed")
MODULES = dict(andrey="andrey", tetrad="Tetrad", tetrad76="Tetrad", causallearn="causal-learn", pgmpy_="pgmpy", whydra="whydra", lingam_="lingam", additive="dodiscover")
ONE = {"flop": ("FLOP", "flopsearch"), "xges": ("XGES", "XGES"), "locals_": ("LoCaLS", "LoCaLS"), "dicola:fci": ("DiCoLa", "DiCoLa"), "continuous:dagma": ("DAGMA", "dagma"), "continuous:notears": ("NOTEARS", "notears"), "continuous:dagma-mlp": ("DAGMA", "dagma"),
       "pretrained:avici": ("AVICI", "avici"), "pretrained:cdfm": ("CDFM", "CDFM"), "pretrained:foundcause": ("FoundCause", "FoundCause"), "pretrained:tabcausal": ("TabCausal", "TabCausal")}
FOR_HIDDEN = {"FCI", "FCI+", "RFCI", "GFCI", "BFCI", "GRaSP-FCI", "FCIT", "DiCoLa", "DiCoLa+", "LoCaLS", "L-MARVEL"}  # they return another kind of graph

# rcd: the entry that counts for a kind of data, and the others that are shown next to it
OWN = {("ours:rsl_d", "b+"): ("rsl_d+search|rcd", "auto, search_orders"), ("ours:rsl_d", "b"): ("rsl_d|rcd", "auto"), ("ours:l_marvel", "b"): ("l_marvel|rcd", "auto"),
       ("ours:rsl_d", "fz+"): ("rsl_d fisher_z+search|rcd", "fisher_z, search_orders"), ("ours:rsl_d", "fz"): ("rsl_d fisher_z|rcd", "fisher_z"), ("ours:rsl_d", "chi"): ("rsl_d chi_square|rcd", "chi_square"),
       ("ours:l_marvel", "fz"): ("l_marvel fisher_z|rcd", "fisher_z"), ("ours:l_marvel", "chi"): ("l_marvel chi_square|rcd", "chi_square")}
MAIN = ["rsl_d+search|rcd", "rsl_d|rcd", "rsl_d|rcd", "l_marvel|rcd", "rsl_d+search|rcd"]  # for each of KINDS
TOOLS, PAG = {}, set()


def add(key, name, library, **more):
    if key not in TOOLS:
        TOOLS[key] = dict(name=name, library=library, index=len(TOOLS), **more)
        if name in FOR_HIDDEN:
            PAG.add(key)
    return key


for (_, _), (_key, _text) in OWN.items():
    name = "L-MARVEL" if _key.startswith("l_") else "RSL-D, search_orders" if "+search" in _key else "RSL-D"
    add(_key, name, "rcd", ours=1 if _key in MAIN else 2)


def tool_of(method):
    """(key of the tool, what kind of score or test) of a method such as tetrad:boss-bdeu."""
    if method in ONE:
        name, library = ONE[method]
        return add(f"{name}|{library}", name, library), "neural network" if method.endswith("mlp") else ""
    module, _, variant = method.partition(":")
    pcalg = variant.startswith("pcalg-")
    algorithm, _, suffix = variant.removeprefix("pcalg-").partition("-")
    library = "DiCoLa" if module == "dicola" else ("pcalg" if pcalg else "bnlearn") if module == "rlang" else MODULES[module]
    name = ALGORITHMS.get(algorithm.lower(), algorithm)
    words = [VARIANTS.get(suffix, suffix)] if suffix else []
    if module.startswith("tetrad"):
        words.append("version 7.6.10" if module == "tetrad76" else "version 8.0.0")
    return add(f"{name}|{library}", name, library), ", ".join(words)
