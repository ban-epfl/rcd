"""Turns the result tables of the benchmark into the data of the page: scores.json, graphs/DATA SET/CASE.json and small/KIND.json.

usage: python build.py TABLES OUT

TABLES is a folder with runs.csv and genes.csv (one row per run, all from one type of machine), settings.json (what each setting means), sources.json (what each data set is), and
graphs/ with the true and the learned graphs of the first run of every case. Graphviz (dot) is needed. Nothing else of the input reaches the output: no paths, hosts or messages.

What is shown for a tool on a data set:
- rcd with its fixed settings
- any other algorithm of a library once, with the setting and the score or test that is best on this data set, among all that ran
- a run that crashed or was over the limit is null; the page counts it as F1 0 and shows it
"""

import json, os, re, subprocess, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from catalog import CASE, CITE, KINDS, LIBRARIES, MAIN, OWN, PAG, SETS, TOOLS, set_of, tool_of

COLUMNS = ["id", "track", "family", "setting", "seed", "n", "N", "hidden", "method", "name", "status", "seconds", "edges", "true_edges", "link_precision", "link_f1", "edge_f1", "mark_f1"]
LIMIT = 900  # seconds


def read(folder):
    t = pd.read_csv(folder + "/runs.csv", usecols=COLUMNS, low_memory=False)
    t = t[~t.setting.str.contains("-raw", regex=False) & ~t.status.str.startswith("load") & ~t.method.str.startswith(("controls", "lasso"))]
    t = t[t.track.isin(list("BCDS"))]
    twice = set(t.id[t.track == "D"])  # some of the data sets with 1,000 variables were made for two tracks
    same = "D" + t.id.str[1:]
    t = t.assign(id=same.where((t.track == "S") & same.isin(twice), t.id))
    t = t.assign(track=t.id.str[0]).drop_duplicates(["id", "method", "name"])
    t = t.assign(set=[set_of(*x) for x in zip(t.track, t.family, t.setting, t.n, t.hidden)])
    t = t[t.set.notna()]
    return t.assign(case=[CASE(*x) for x in zip(t.track, t.family, t.setting, t.N)], directed=t.mark_f1.where(t.hidden, t.edge_f1))


def group(t):
    """{data set: {case: {method: {setting: {run ID: run}}}}} as plain dictionaries, which are much faster here than tables."""
    tree = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    for r in t.sort_values("seed", kind="stable").itertuples(index=False):
        tree[r.set][r.case][r.method][r.name][r.id] = r
    return tree


def mean(runs, measure):
    return sum(getattr(r, measure) for r in runs if r.status == "ok") / len(runs)


def label(settings, method, name):
    """The setting in words, for example "level 0.01"."""
    about = settings.get(method, {}).get(name, {})
    words = "level", "penalty", "threshold", "restarts", "iss", "sample_prior", "depth", "max_level"
    text = [f"{k.replace('_', ' ')} {v}" for k, v in about.items() if k in words and v is not None]
    return ", ".join(text + ([f"at most {about['rows']:,} rows"] if about.get("rows") else []))


def runs_of(case):
    """{run ID: one of its runs}"""
    return {k: r for settings in case.values() for some in settings.values() for k, r in some.items()}


def best_of_tools(case, measure, total, hidden):
    """{tool: (variant, runs)}: of all settings, scores and tests of one algorithm in one library the best one on this case, and the fastest of equal ones."""
    best = {}
    for method, settings in case.items():
        if method.startswith("ours"):
            continue
        tool, variant = tool_of(method)
        if measure == "directed" and not hidden and tool in PAG:
            continue
        for runs in map(list, map(dict.values, settings.values())):
            key = mean(runs, measure), -sum(r.seconds if r.status == "ok" else LIMIT for r in runs)
            if len(runs) == total and (tool not in best or key > best[tool][0]):
                best[tool] = key, variant, runs
    return {tool: rest for tool, (_, *rest) in best.items()}


def ours(case):
    return {OWN[method, name][0]: (OWN[method, name][1], list(runs.values())) for method, settings in case.items() if method.startswith("ours") for name, runs in settings.items() if (method, name) in OWN}


def links_of(runs):
    """Mean number of links that are right, that are right except for the direction, and that are wrong. A run without a graph has none."""
    sums = [0, 0, 0]
    for r in runs:
        if r.status == "ok":
            both, same = r.link_precision * r.edges, r.edge_f1 * (r.edges + r.true_edges) / 2
            sums = [sums[0] + same, sums[1] + both - same, sums[2] + r.edges - both]
    return [float(f"{x / len(runs):.4g}") for x in sums]


def rows_of(case, settings, texts):
    """One row per tool: [tool, F1 with direction of each run or 0, F1 of links of each run or 0, seconds, text of the variant and setting,
    how each run ended if not all did, links that are right, off in the direction, wrong].
    A tool has two rows if another setting, score or test is best for the links than for the directions.
    Also returns the ID of the first run and that run of each row."""
    ids = runs_of(case)
    first = min(ids, key=lambda k: ids[k].seed)
    found = {}
    for place, measure in enumerate(("directed", "link_f1")):
        for tool, (text, runs) in ours(case).items():
            found.setdefault((TOOLS[tool]["index"], runs[0].method, runs[0].name), (text, runs, [0, 0]))[2][place] = 1
        for tool, (variant, runs) in best_of_tools(case, measure, len(ids), ids[first].hidden).items():
            text = ", ".join(x for x in (variant, label(settings, runs[0].method, runs[0].name)) if x)
            found.setdefault((TOOLS[tool]["index"], runs[0].method, runs[0].name), (text, runs, [0, 0]))[2][place] = 1
    rows = []
    for (tool, *_), (text, runs, used) in found.items():
        f1 = [[round(1000 * getattr(r, m)) if r.status == "ok" else None for r in runs] if use else 0 for m, use in zip(("directed", "link_f1"), used)]
        seconds = [r.seconds for r in runs if r.status == "ok"]
        ends = "" if len(seconds) == len(runs) else "".join({"ok": "-", "limit": "t"}.get(r.status, "e") for r in runs)  # -: ended, t: over the time limit, e: error or out of memory
        rows.append(([tool, *f1, float(f"{sum(seconds) / len(seconds):.3g}") if seconds else None, texts.setdefault(text, len(texts)), ends, *links_of(runs)], next(r for r in runs if r.id == first)))
    rows.sort(key=lambda r: r[0][0])
    return [row for row, _ in rows], (first, [run for _, run in rows])


def license_of(source):
    """The short name of a license: the first words of the note on it"""
    found = re.match(r"CC BY(-SA)?( \d\.\d)?|MIT|A?GPL-\d\.\d|Apache \d\.\d", source.get("license", ""))
    return found[0].replace("BY-SA", "BY-SA 3.0") if found else ""


def scores(tree, folder):
    settings, sources = (json.load(open(f"{folder}/{x}.json")) for x in ("settings", "sources"))
    sources = {s["key"].lower(): s for s in sources}
    texts, sets, drawn = {"": 0}, [], {}
    for key, about in SETS.items():
        if key not in tree:
            continue
        source = sources.get(about.get("source", key), {})
        cases = []
        for (order, name), case in sorted(tree[key].items()):
            runs = list(runs_of(case).values())
            rows, drawn[key, len(cases)] = rows_of(case, settings, texts)
            cases.append(dict(name=name, n=max(r.n for r in runs), rows=runs[0].N, main=int(runs[0].track != "S" or runs[0].family == "linear-weak-net"), links=round(sum(r.true_edges for r in runs) / len(runs)), runs=len(runs), scores=rows))
        sets.append(dict(key=key, name=about["name"], kind=about["kind"], about=about.get("about") or source.get("sentence", ""), url=about.get("url") or source.get("url", ""),
                         license=license_of(source), cite=CITE.get(key), cases=cases))
    tools = [dict(key=k, name=v["name"], library=v["library"], ours=v.get("ours", 0), pag=int(k in PAG)) for k, v in TOOLS.items()]
    return dict(kinds=KINDS, main=MAIN, libraries=LIBRARIES, tools=tools, texts=list(texts), sets=sets), drawn


GENES = dict(k562=("K562 leukemia cells", "replogle", {"k562-log": "all variation", "k562-resid": "batch and cell cycle removed"}),
             rpe1=("RPE1 retina cells", "replogle", {"rpe1-log": "all variation", "rpe1-resid": "batch and cell cycle removed"}),
             melanoma=("Melanoma cells", "frangieh", {"control-log": "untreated", "ifng-log": "with interferon", "coculture-log": "with T cells"}),
             yeast=("Yeast", "yeast", {"deleted": "deleted genes", "all": "all genes"}))


def genes(folder):
    """Share of the learned links that a knock-out confirms, next to the same number of strongest correlations and to random pairs."""
    g = pd.read_csv(folder + "/genes.csv")
    sources = {s["key"]: s for s in json.load(open(folder + "/sources.json"))}
    g = g[(g.reading == "links") & ~g.method.str.startswith(("controls", "lasso"))]
    result = []
    for key, (name, family, cases) in GENES.items():
        rows = []
        for setting, words in cases.items():
            part, best = g[(g.family == family) & (g.setting == setting)], {}
            for r in part.itertuples():
                own = r.method.startswith("ours")
                if own and (r.method, r.name) not in OWN or not own and r.name != "rec":
                    continue
                tool = OWN[r.method, r.name][0] if own else tool_of(r.method)[0]
                ok = r.status == "ok" and r.predictions > 0
                row = [TOOLS[tool]["index"], round(1000 * r.precision) if ok else None, round(1000 * r.correlation) if ok else None, int(r.predictions) if ok else 0,
                       float(f"{r.seconds:.3g}") if r.status == "ok" else None, {"ok": "", "limit": "t"}.get(r.status, "e")]
                if tool not in best or (row[1] or 0) > (best[tool][1] or 0):
                    best[tool] = row
            if family == "frangieh":  # "auto" was stopped after 35 minutes
                best |= {tool: [TOOLS[tool]["index"], None, None, 0, None, "s"] for tool in ("rsl_d|rcd", "rsl_d+search|rcd")}
            rows.append(dict(name=words, chance=round(1000 * part.base.iloc[0], 1), scores=sorted(best.values())))
        source = sources[dict(melanoma="frangieh", yeast="kemmeren").get(key, key)]
        result.append(dict(key=key, name=name, about=source["sentence"], url=source["url"], license=license_of(source), cases=rows))
    return result


# Graphs

FULL = 250, 500  # a graph with more variables or links than this is shown in part
PART = 80, 200
KIND = {(3, 3): 0, (3, 2): 1, (1, 1): 2, (1, 2): 3, (2, 2): 4, (3, 1): 5}  # marks at the two ends (1: circle, 2: arrow, 3: none), as one number


def links(graph):
    """{(i, j): kind} for each pair i < j that is linked, with kind = -k if the link is j to i"""
    result = {}
    for i, j, a, b in graph.tolist():
        i, j, a, b = (i, j, a, b) if i < j else (j, i, b, a)
        result[i, j] = KIND[a, b] if (a, b) in KIND else -KIND[b, a]
    return result


def part_of(true, n):
    """The variables that are drawn: all of a small graph, else up to 80 that are near each other in the true graph. The learned graphs play no role."""
    if n <= FULL[0] and len(true) <= FULL[1]:
        return list(range(n))
    near = defaultdict(list)
    for i, j in sorted(true):
        near[i].append(j)
        near[j].append(i)
    seen, groups = set(), []  # connected parts
    for k in range(n):
        if k not in seen:
            group = [k]
            seen.add(k)
            for x in group:
                new = [y for y in near[x] if y not in seen]
                group += new
                seen.update(new)
            groups.append(group)
    chosen, count = set(), 0
    for group in sorted(groups, key=len, reverse=True):
        chosen.add(group[0])
        queue = [group[0]]
        for x in queue:  # four neighbors at a time, so that one with many links does not fill the picture
            new = [y for y in near[x] if y not in chosen]
            for y in new[:4]:
                count += sum(z in chosen for z in near[y])
                chosen.add(y)
                queue.append(y)
                if len(chosen) == PART[0] or count > PART[1]:
                    return sorted(chosen)
            if len(new) > 4:
                queue.append(x)
        if len(chosen) == PART[0]:
            break
    return sorted(chosen)


def layout(count, dag, true, saved):
    """Position of every variable, by Graphviz. Small DAGs have their arrows downwards. Kept in the file saved."""
    if os.path.exists(saved):
        same, at = json.load(open(saved))
        if same == [count, sorted(map(list, true))]:
            return at

    def run(engine, edges, directed):
        arrow, start = ("->", "digraph") if directed else ("--", "graph")
        node = "shape=point, width=.12" if engine == "sfdp" else "shape=box, height=.32, width=.3, fixedsize=true"
        text = f"{start} {{ nodesep=.22; ranksep=.42; overlap=prism; K=.5; node [{node}];" + "".join(f"{k};" for k in range(count)) + "".join(f"{a}{arrow}{b};" for a, b in edges) + "}"
        lines = subprocess.run(["dot", "-Tplain", "-K" + engine], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
        place = {int(x[1]): (float(x[2]), -float(x[3])) for x in map(str.split, lines) if x[0] == "node"}
        return np.array([place[k] for k in range(count)])

    size = lambda at: np.maximum(np.ptp(at, axis=0), 1e-6)
    at = run("dot", dag, True) if dag is not None and count <= 80 and len(dag) < 2.2 * count else None
    if at is None or not .7 < size(at)[0] / size(at)[1] < 2.6:
        at = run("neato" if count <= 60 else "sfdp", list(true), False)
        at = at - at.mean(axis=0)
        at = at @ np.linalg.svd(at, full_matrices=False)[2].T  # the longer side is the width
    ratio = np.clip(size(at)[0] / size(at)[1], 1.1, 1.7)
    at = (at - at.min(axis=0)) / size(at)
    at = np.round(at * (1000, 1000 / ratio)).astype(int).tolist()
    os.makedirs(os.path.dirname(saved), exist_ok=True)
    json.dump([[count, sorted(map(list, true))], at], open(saved, "w"))
    return at


def difference(true, learned, keep):
    """What is needed to draw a learned graph: [numbers of the true links that are missing], [number of a true link, the kind it was given], [wrong links as i, j, kind]"""
    number = {pair: k for k, pair in enumerate(true)}
    missing = [number[p] for p in true if p not in learned]
    off = [x for p, k in true.items() if p in learned and learned[p] != k for x in (number[p], learned[p])]
    wrong = [x for p, k in learned.items() if p not in true and p[0] in keep and p[1] in keep for x in (keep[p[0]], keep[p[1]], k)]
    return [missing, off, wrong]


def row_of_library(case, kind, place):
    """The row that stands for each library, as on the page: rcd with its main entry, any other with its most accurate algorithm, the fastest one of equals."""
    tools, best = list(TOOLS.items()), {}
    for k, row in enumerate(case["scores"]):
        key, tool = tools[row[0]]
        if row[place] == 0 or tool["library"] == "rcd" and key != MAIN[kind]:
            continue
        f1, lost = row[place], row[place].count(None)
        seconds = 1e9 if row[3] is None else (row[3] * (len(f1) - lost) + LIMIT * lost) / len(f1)
        order = -sum(x or 0 for x in f1) / len(f1), seconds
        if tool["library"] not in best or order < best[tool["library"]][0]:
            best[tool["library"]] = order, k
    return {k for _, k in best.values()}


def examples(tree, sets, runs, folder, out):
    """For the first run of every case: the true graph and what each tool made of it, one file per case, and one file per kind of data with the usual case of each data set."""
    small, columns = defaultdict(dict), json.load(open(folder + "/graphs/names/columns.json"))  # {ID: names of the columns}
    jobs = [(s, k, c) for s in sets for k, c in enumerate(s["cases"])]

    def draw(job):
        s, k, c = job
        first, by_row = runs[s["key"], k]
        truth = np.load(f"{folder}/graphs/true/{first}/truth.npz")
        true, n = links(truth["graph"]), len(truth["order"])
        chosen = part_of(true, n)
        keep = {v: i for i, v in enumerate(chosen)}
        inner = {p: kind for p, kind in true.items() if p[0] in keep and p[1] in keep}
        names = [columns[first][v] for v in chosen] if first in columns else None
        dag = [[keep[a], keep[b]] for a, b in truth["dag"].tolist() if a in keep and b in keep] if "dag" in truth else None
        at = layout(len(chosen), dag, [(keep[a], keep[b]) for a, b in inner], f"{folder}/places/{s['key']}-{k}.json")
        learned = []
        for r in by_row:
            file = f"{folder}/graphs/learned/{first}/{r.method.replace(':', '-')}@{r.name}@1.npy"
            learned.append(difference(inner, links(np.load(file)), keep) if r.status == "ok" else None)
        picture = dict(n=n, at=[x for p in at for x in p], true=[x for (i, j), kind in inner.items() for x in (keep[i], keep[j], kind)], learned=learned)
        if names:
            picture["names"] = names
        return s, k, picture

    with ThreadPoolExecutor(4) as pool:
        for s, k, picture in pool.map(draw, jobs):
            os.makedirs(f"{out}/graphs/{s['key']}", exist_ok=True)
            json.dump(picture, open(f"{out}/graphs/{s['key']}/{k}.json", "w"), separators=(",", ":"))
            usual = next((i for i, c in enumerate(s["cases"]) if c["name"].startswith("2,000 rows")), 0)
            if k == usual:
                rows = row_of_library(s["cases"][k], s["kind"], 1) | row_of_library(s["cases"][k], s["kind"], 2)
                small[s["kind"]][s["key"]] = {x: y for x, y in picture.items() if x not in ("names", "learned")} | dict(learned={i: picture["learned"][i] for i in sorted(rows)})
    os.makedirs(f"{out}/small", exist_ok=True)
    for kind, pictures in small.items():
        json.dump(pictures, open(f"{out}/small/{kind}.json", "w"), separators=(",", ":"))


def main():
    folder, out = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    tree = group(read(folder))
    result, runs = scores(tree, folder)
    examples(tree, result["sets"], runs, folder, out)
    result["genes"] = genes(folder)
    json.dump(result, open(out + "/scores.json", "w"), separators=(",", ":"), ensure_ascii=False)
    cases = [c for s in result["sets"] for c in s["cases"]]
    print(len(result["sets"]), "data sets,", len(cases), "cases,", sum(len(c["scores"]) for c in cases), "rows,", os.path.getsize(out + "/scores.json") // 1000, "kB")


if __name__ == "__main__":
    main()
