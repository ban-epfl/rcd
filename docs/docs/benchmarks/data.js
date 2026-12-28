// The scores of all libraries, and how they are summarized

// A new version of the website gives all files of this page a new ?v=, so that a browser does not mix old and new ones
const version = new URL(import.meta.url).search
export const load = path => fetch(new URL(`data/${path}${version}`, import.meta.url)).then(r => r.json())

const raw = await load("scores.json")
export const KINDS = raw.kinds
export const SETS = raw.sets
export const GENES = raw.genes
export const TOOLS = raw.tools // the algorithms, each of one library
export const LIBRARIES = raw.libraries // {name: [version, address]}
export const LIBS = Object.keys(LIBRARIES)

// The entry of rcd that counts, for each kind of data
const MAIN = raw.main.map(key => TOOLS.findIndex(t => t.key === key))
export const isMain = (tool, kind) => MAIN[kind] === tool

export const state = { measure: "d" } // d: edges with direction, l: edges only

const mean = list => list.reduce((sum, x) => sum + (x ?? 0), 0) / list.length
const unique = list => [...new Set(list)]

// A run without a graph counts with the whole limit. The time is null if no run gave a graph.
const LIMIT = 900
function meanOfRuns(sec, runs) {
  const lost = runs.filter(x => x === null).length
  return lost === runs.length ? null : (sec * (runs.length - lost) + LIMIT * lost) / runs.length
}
function meanTime(values) {
  if (values.every(v => v.sec === null)) return null
  return Math.exp(mean(values.map(v => Math.log(Math.max(v.sec ?? LIMIT, 0.001)))))
}

for (const set of SETS)
  set.cases.forEach((c, i) => {
    Object.assign(c, { set, i, by: { d: new Map(), l: new Map() } })
    c.scores.forEach(([tool, d, l, sec, text, ends, right, off, wrong], row) => {
      for (const [measure, runs] of [["d", d], ["l", l]])
        if (runs)
          c.by[measure].set(tool, {
            tool, row, runs, ends, right, off, wrong,
            f1: mean(runs) / 1000,
            sec: meanOfRuns(sec, runs),
            text: raw.texts[text],
            failed: runs.filter(x => x === null).length,
          })
    })
  })

export const setsOf = kind => SETS.filter(s => s.kind === kind)
export const setOf = key => SETS.find(s => s.key === key)
export const defaultCase = set => Math.max(0, set.cases.findIndex(c => /^2,000 rows/.test(c.name)))
export const toolsOf = c =>
  [...c.by[state.measure].values()].sort((a, b) => b.f1 - a.f1 || (a.sec ?? 1e9) - (b.sec ?? 1e9))

// A library on one case: rcd with its main entry, any other with its most accurate algorithm, the fastest one of equals
export function libOf(c, lib) {
  if (lib === "rcd") return c.by[state.measure].get(MAIN[c.set.kind])
  return [...c.by[state.measure].values()]
    .filter(v => TOOLS[v.tool].library === lib)
    .sort((a, b) => b.f1 - a.f1 || (a.sec ?? 1e9) - (b.sec ?? 1e9))[0]
}

function summary(lib, values) {
  return {
    lib,
    f1: mean(values.map(v => v.f1)),
    sec: meanTime(values),
    failed: values.reduce((n, v) => n + v.failed, 0),
    runs: values.reduce((n, v) => n + v.runs.length, 0),
    names: unique(values.map(v => TOOLS[v.tool].name)),
  }
}

export function libOfSet(set, lib) {
  const cases = set.cases.filter(c => c.main)
  const values = cases.map(c => libOf(c, lib)).filter(Boolean)
  return values.length ? summary(lib, values) : null
}

// All data sets of one kind. The libraries did not run on the same settings, so only the settings count that every shown
// library has run. A library that would leave less than half of them is not shown.
const known = {}
export function all(kind) {
  return (known[kind + state.measure] ??= compare(kind))
}
function compare(kind) {
  const cases = setsOf(kind).flatMap(s => s.cases.filter(c => c.main))
  const have = LIBS.map(lib => [lib, cases.filter(c => libOf(c, lib))]).filter(([, own]) => own.length)
  have.sort((a, b) => (b[0] === "rcd") - (a[0] === "rcd") || b[1].length - a[1].length)
  const shown = []
  let same = cases
  for (const [lib, own] of have) {
    const next = same.filter(c => own.includes(c))
    if (next.length < cases.length / 2) continue
    same = next
    shown.push(lib)
  }
  const values = Object.fromEntries(shown.map(lib => [lib, summary(lib, same.map(c => libOf(c, lib)))]))
  return { values, cases: same }
}

export const f = x => x.toFixed(2)
export const count = x => x.toLocaleString("en")
export function secs(x) {
  if (x === null || x === undefined) return "–"
  if (x < 0.0095) return x.toFixed(3) + " s"
  if (x < 1) return x.toFixed(2) + " s"
  if (x < 9.95) return x.toFixed(1) + " s"
  if (x < 99.5) return x.toFixed(0) + " s"
  return (x / 60).toFixed(1) + " min"
}
const NAMES = { flopsearch: "FLOP", andrey: "Andrey" } // the other libraries write their names like their packages
export const libLabel = lib => NAMES[lib] ?? lib
export const measureName = () => (state.measure === "l" ? "F1, edges only" : "F1, edges with direction")

// Why runs gave no graph: ends has a t for each one over the limit, and an e for each other one
export function whyNot(v) {
  const n = letter => v.ends.split(letter).length - 1
  const reasons = []
  if (n("t")) reasons.push(`${n("t")} over 15 min`)
  if (n("e")) reasons.push(`${n("e")} with an error or out of memory`)
  return reasons.join(", ")
}

export const $ = (selector, el = document) => el.querySelector(selector)
export const $$ = (selector, el = document) => [...el.querySelectorAll(selector)]
export const esc = text =>
  String(text).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c])
