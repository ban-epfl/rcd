// The panel that opens at the side: a data set, an algorithm, a library, a graph, or how everything was run
import {
  $, $$, GENES, KINDS, LIBRARIES, SETS, TOOLS,
  count, defaultCase, esc, f, isMain, libLabel, libOfSet, secs, setOf, setsOf, state, toolsOf, whyNot,
} from "./data.js"
import { Net, colorKey, inPart, mini, picture, stateOf } from "./graph.js"

export const link = (url, text) => `<a href="${url}" target="_blank" rel="noopener">${esc(text)}</a>`

// Controls

// A few choices next to each other; items: [[key, name]]
export function segment(el, items, get, set) {
  el.classList.add("seg")
  el.innerHTML = items.map(([key, name]) => `<button data-k="${key}">${name}</button>`).join("")
  const mark = () => $$("button", el).forEach(b => b.setAttribute("aria-pressed", String(get()) === b.dataset.k))
  el.onclick = e => {
    const b = e.target.closest("button")
    if (!b) return
    set(b.dataset.k)
    mark()
  }
  mark()
  return mark
}

export const options = (items, chosen) =>
  items.map(([key, name]) => `<option value="${key}"${key === chosen ? " selected" : ""}>${esc(name)}</option>`).join("")

export const select = (label, items, chosen) =>
  `<label class="choice"><select aria-label="${label}">${options(items, chosen)}</select></label>`

export function measureSwitch(el) {
  const items = [["d", "With direction"], ["l", "Edges only"]]
  const set = measure => {
    state.measure = measure
    dispatchEvent(new Event("measure"))
  }
  return segment(el, items, () => state.measure, set)
}

// Hints for a mouse, on every element with data-tip

const tip = $(".tip")
addEventListener("pointermove", e => {
  const text = e.pointerType !== "touch" && e.target.closest?.("[data-tip]")?.dataset.tip
  tip.classList.toggle("on", !!text)
  if (!text) return
  tip.innerHTML = text
  const { width, height } = tip.getBoundingClientRect()
  const below = e.clientY + 18 + height < innerHeight
  tip.style.left = Math.min(innerWidth - width - 8, e.clientX + 12) + "px"
  tip.style.top = (below ? e.clientY + 18 : e.clientY - height - 12) + "px"
})

// Opening and closing. The back button of the browser goes back to the view before, and in the end closes the panel.

const panel = $(".panel")
const veil = $(".veil")
let before // what had the focus

const isOpen = () => panel.classList.contains("on")
const depth = () => history.state?.depth ?? 0

function show(view) {
  panel.classList.toggle("on", !!view)
  veil.classList.toggle("on", !!view)
  document.documentElement.style.overflow = view ? "hidden" : ""
  removeEventListener("measure", redraw)
  if (!view) return before?.focus({ preventScroll: true })
  panel.innerHTML = '<button class="x" aria-label="Close">×</button><div></div>'
  panel.scrollTop = 0
  $(".x", panel).onclick = close
  const [name, ...args] = view
  views[name](panel.lastChild, ...args)
  if (depth() > 1) {
    panel.lastChild.insertAdjacentHTML("afterbegin", '<button class="back">Back</button>')
    $(".back", panel).onclick = () => history.back()
  }
  panel.focus({ preventScroll: true })
}
export function open(...view) {
  if (!isOpen()) before = document.activeElement
  history.pushState({ view, depth: depth() + 1 }, "")
  show(view)
}
function close() {
  if (depth()) history.go(-depth())
  else show()
}
veil.onclick = close
addEventListener("keydown", e => e.key === "Escape" && isOpen() && close())
addEventListener("popstate", () => show(history.state?.view))

// What a view shows again after a change of the measure
let redraw = () => {}
function drawWith(draw) {
  redraw = draw
  addEventListener("measure", redraw)
  draw()
}

// Rows of a table: a name, a bar, the F1 and the time

const track = (width, color, runs = []) =>
  `<span class="track ${color}"><i style="width:${100 * width}%"></i>${
    runs.length > 1 ? runs.map(x => `<b style="left:${(x ?? 0) / 10}%"></b>`).join("") : ""
  }</span>`
const colorOf = (tool, kind) => (isMain(tool, kind) ? "r" : TOOLS[tool].ours ? "q" : "")

const row = (attributes, name, v, color, noGraph = v?.sec === null) =>
  `<button class="row" ${attributes}><span class="name">${name}</span>${track(v?.f1 ?? 0, color, v?.points)}
    <span>${v && !noGraph ? f(v.f1) : "–"}</span>
    <span class="t">${!v ? "no result" : noGraph ? "no graph" : secs(v.sec)}</span></button>`

function toolLabel(tool) {
  const { name, library } = TOOLS[tool]
  const same = name.toLowerCase() === library.toLowerCase() || name === "FLOP"
  return esc(name) + (same ? "" : ` <span class="lib">${esc(libLabel(library))}</span>`)
}
const marvel = tool => (TOOLS[tool].pag ? "l_marvel, " : "")
const ownLabel = v =>
  `rcd <span class="lib">${marvel(v.tool)}${esc(v.text.replace(", search_orders", " + search"))}</span>`

function amounts(v, c) {
  const missing = Math.max(0, c.links - v.right - v.off)
  const number = x => (x < 10 ? +x.toFixed(1) : count(Math.round(x)))
  const parts = [
    ["right", v.right, "right"],
    ["off", v.off, "wrong direction"],
    ["miss", missing, "missing"],
    ["wrong", v.wrong, "wrong"],
  ]
  const bars = parts.filter(([, x]) => x > 0.04).map(([k, x]) => `<i class="k-${k}" style="flex:${x} 0 0"></i>`)
  return `<span class="counts">${bars.join("")}</span>${parts.map(([, x, text]) => `${number(x)} ${text}`).join(", ")}`
}

const views = {
  set(el, key, i = 0) {
    const set = setOf(key)
    const c = set.cases[i]
    const { cases } = set
    el.innerHTML = `<h2>${esc(set.name)}</h2>
      <p class="say">${esc(set.about)} ${set.url ? link(set.url, "Source") : ""}</p>
      <p class="facts">${count(c.n)} variables, ${count(c.links)} edges<span class="part"></span>${set.license ? ", " + esc(set.license) : ""}</p>
      ${set.cite ? `<p class="facts">${esc(set.cite.full)} ${link(set.cite.url, "Paper")}</p>` : ""}
      <div class="pic small"></div><div class="bar cases"></div><div class="bar"><div class="m"></div></div>
      <ol class="rank"></ol>`
    picture(c).then(p => {
      $(".pic", el).innerHTML = mini(p)
      $(".part", el).textContent = inPart(p)
    })

    const go = k => {
      const view = ["set", key, +k]
      history.replaceState({ ...history.state, view }, "")
      show(view)
    }
    const items = cases.map((x, k) => [k, x.name])
    const box = $(".cases", el)
    if (cases.length === 1) box.textContent = c.name
    else if (cases.every(x => x.name.length < 13)) segment(box.appendChild(document.createElement("div")), items, () => i, go)
    else {
      box.innerHTML = select("Setting", items, i)
      $("select", box).onchange = e => go(e.target.value)
    }

    const list = $(".rank", el)
    measureSwitch($(".m", el))
    drawWith(() => {
      const line = v => {
        const name = TOOLS[v.tool].ours ? ownLabel(v) : toolLabel(v.tool)
        const main = isMain(v.tool, set.kind)
        const value = { ...v, points: v.runs }
        const failed = v.failed === v.runs.length
        return `<li>${row(`data-t="${v.tool}" aria-expanded="false"`, main ? `<b>${name}</b>` : name, value, colorOf(v.tool, set.kind), failed)}</li>`
      }
      list.innerHTML = toolsOf(c).map(line).join("")
    })
    list.onclick = e => {
      const button = e.target.closest(".row")
      if (!button) return
      const wasOpen = button.getAttribute("aria-expanded") === "true"
      $$(".more", list).forEach(x => x.remove())
      $$(".row", list).forEach(x => x.setAttribute("aria-expanded", false))
      if (wasOpen) return
      button.setAttribute("aria-expanded", true)
      button.after(details(c, c.by[state.measure].get(+button.dataset.t)))
    }
  },

  tool(el, tool) {
    const { name, library } = TOOLS[tool]
    const [version, url] = LIBRARIES[library]
    el.innerHTML = `<h2>${esc(name)}</h2><p class="facts">${url ? link(url, libLabel(library)) : libLabel(library)} ${esc(version)}</p>`
    overSets(el, set => {
      const got = set.cases.map(c => c.by[state.measure].get(tool)).filter(Boolean)
      if (!got.length) return null
      const ended = got.filter(v => v.sec !== null)
      return {
        f1: got.reduce((sum, v) => sum + v.f1, 0) / got.length,
        points: got.map(v => 1000 * v.f1),
        sec: ended.length ? Math.max(...ended.map(v => v.sec)) : null,
      }
    }, kind => colorOf(tool, kind))
  },

  lib(el, lib) {
    const [version, url] = LIBRARIES[lib]
    el.innerHTML = `<h2>${esc(libLabel(lib))}</h2><p class="facts">${url ? link(url, version) : esc(version)}</p>`
    overSets(el, set => libOfSet(set, lib), () => (lib === "rcd" ? "r" : ""))
  },

  async graph(el, key, i, chosen) {
    const set = setOf(key)
    const c = set.cases[i]
    const p = await picture(c)
    const name = v =>
      TOOLS[v.tool].ours ? `rcd, ${marvel(v.tool)}${v.text}` : `${TOOLS[v.tool].name}, ${libLabel(TOOLS[v.tool].library)}`
    const items = toolsOf(c).filter(v => stateOf(p, v.row) === "ok").map(v => [v.row, name(v)])
    const here = stateOf(p, chosen) === "ok"
    if (!here) items.unshift(["", ""])
    el.insertAdjacentHTML("beforeend", `<h2>${esc(set.name)}</h2>
      <p class="facts">${esc(c.name)}${inPart(p)}</p>
      <div class="bar">${select("Algorithm", items, here ? chosen : "")}</div>
      <div class="pic"></div><p class="found"></p><p class="key">${colorKey()}</p>`)
    const found = $(".found", el)
    const net = new Net($(".pic", el), x => (found.innerHTML = x ? `<b>${esc(x.text)}</b>` : ""))
    $("select", el).onchange = e => e.target.value && net.show(p, +e.target.value)
    net.show(p, here ? chosen : null)
    if (!here) found.textContent = "Did not finish. This is the true graph."
  },

  gene(el, key) {
    const gene = GENES.find(g => g.key === key)
    const line = (c, max) => ([tool, share, strongest, , sec, end]) => {
      const { ours, key } = TOOLS[tool]
      const main = key === "rsl_d+search|rcd"
      const text = (key.includes("fisher_z") ? "fisher_z" : "auto") + (key.includes("+search") ? " + search" : "")
      const name = ours ? `rcd <span class="lib">${text}</span>` : toolLabel(tool)
      const time = share !== null ? secs(sec) : end === "s" ? "&gt;35 min" : end ? "no graph" : "no edges"
      return `<li><div class="row"><span class="name">${main ? `<b>${name}</b>` : name}</span>
        ${geneTrack(share, strongest, c.chance, max, ours)}<span>${percent(share)}</span><span class="t">${time}</span></div></li>`
    }
    const table = c => {
      const max = 1.05 * Math.max(c.chance, ...c.scores.flatMap(s => [s[1] ?? 0, s[2] ?? 0]))
      const rows = [...c.scores].sort((a, b) => (b[1] ?? -1) - (a[1] ?? -1))
      return `<h3>${esc(c.name)}</h3><ol class="rank">${rows.map(line(c, max)).join("")}</ol>`
    }
    el.innerHTML = `<h2>${esc(gene.name)}</h2><p class="say">${esc(gene.about)} ${link(gene.url, "Source")}</p>
      <p class="facts">${esc(gene.license)}</p>${gene.cases.map(table).join("")}`
  },

  how(el) {
    el.innerHTML = $("#how-it-was-run").innerHTML
    $(".versions", el).innerHTML = Object.entries(LIBRARIES)
      .map(([lib, [version, url]]) => `${url ? link(url, libLabel(lib)) : libLabel(lib)} ${esc(version)}`)
      .join(", ")
  },
}

// One row for each data set, for a library or an algorithm
function overSets(el, valueOf, color) {
  el.insertAdjacentHTML("beforeend", '<div class="bar"><div class="m"></div></div><div class="all"></div>')
  measureSwitch($(".m", el))
  drawWith(() => {
    $(".all", el).innerHTML = KINDS.map((name, kind) => {
      const rows = setsOf(kind).map(set => [set, valueOf(set)]).filter(([, v]) => v)
      const lines = rows.map(([set, v]) => `<li>${row(`data-s="${set.key}"`, esc(set.name), v, color(kind))}</li>`)
      return rows.length ? `<h3>${name}</h3><ol class="rank">${lines.join("")}</ol>` : ""
    }).join("")
  })
  $(".all", el).onclick = e => {
    const button = e.target.closest(".row")
    if (button) open("set", button.dataset.s, defaultCase(setOf(button.dataset.s)))
  }
}

// What opens below an algorithm: its settings, what it found, and why runs failed
function details(c, v) {
  const el = document.createElement("div")
  el.className = "more"
  const graph = v.sec !== null
  const own = TOOLS[v.tool].ours ? marvel(v.tool) || "rsl_d, " : ""
  el.innerHTML = `${esc(own + v.text || "no settings")}${amounts(v, c)}
    ${v.failed ? `<br>${v.failed} of ${v.runs.length} runs did not finish: ${whyNot(v)}` : ""}
    <br>${graph ? '<button class="g">See the graph</button>' : ""}<button class="a">All data sets</button>`
  $(".a", el).onclick = () => open("tool", v.tool)
  if (graph) $(".g", el).onclick = () => open("graph", c.set.key, c.i, v.row)
  return el
}

// Genes have no true graph. The bar is the share of the links that a knock-out confirms, the line the share for as many
// of the strongest correlations, and the dotted line the one for pairs at random.

const percent = share => (share === null ? "–" : (share / 10).toFixed(share < 100 ? 1 : 0) + "%")
function geneTrack(share, strongest, chance, max, ours) {
  const at = x => (100 * x) / max + "%"
  const line = strongest === null ? "" : `<u style="left:${at(strongest)}"></u>`
  return `<span class="track ${ours ? "r" : ""}"><i style="width:${at(share ?? 0)}"></i>${line}<s style="left:${at(chance)}"></s></span>`
}

function geneTable(gene) {
  const c = gene.cases[0]
  const best = new Map() // the best algorithm of each library
  for (const [tool, share, strongest, links, , end] of c.scores) {
    const { library, key } = TOOLS[tool]
    if (library === "rcd" && key !== "rsl_d+search|rcd") continue
    if (!best.has(library) || (share ?? -1) > (best.get(library).share ?? -1))
      best.set(library, { tool, share, strongest, links, end })
  }
  const max = 1.05 * Math.max(c.chance, ...[...best.values()].flatMap(v => [v.share ?? 0, v.strongest ?? 0]))
  const rows = [...best].filter(([lib, v]) => v.share !== null || lib === "rcd").sort((a, b) => (b[1].share ?? -1) - (a[1].share ?? -1))
  const lost = [...best.keys()].filter(lib => !rows.some(r => r[0] === lib))
  const line = ([lib, v]) => {
    const hint = v.share === null ? "Did not finish"
      : `<b>${TOOLS[v.tool].name}</b><br>${count(v.links)} edges<br>strongest correlations: ${(v.strongest / 10).toFixed(1)}%`
    const links = v.share !== null ? count(v.links) : v.end === "s" ? "&gt;35 min" : "no graph"
    return `<li class="row" data-tip="${esc(hint)}"><span class="name">${lib === "rcd" ? "<b>rcd</b>" : libLabel(lib)}</span>
      ${geneTrack(v.share, v.strongest, c.chance, max, lib === "rcd")}<span>${percent(v.share)}</span><span class="t">${links}</span></li>`
  }
  return `<div><h3><button class="under" data-g="${gene.key}">${gene.name}</button></h3><ol>${rows.map(line).join("")}</ol>
    ${lost.length ? `<p class="facts">No graph: ${lost.map(libLabel).join(", ")}</p>` : ""}</div>`
}
export function drawGenes(el) {
  $(".genes", el).innerHTML = GENES.map(geneTable).join("")
  $(".genes", el).onclick = e => {
    const button = e.target.closest("[data-g]")
    if (button) open("gene", button.dataset.g)
  }
}
