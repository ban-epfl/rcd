// The graphs. A picture is the first run of one case:
//   at       [x, y, x, y, ...], places of the variables
//   n        number of variables; at has fewer if only a part is drawn
//   names    names of the variables, if they have any
//   true     [i, j, kind, i, j, kind, ...], the true links
//   learned  for each row of the scores what differs from the true links: [missing, changed, wrong], or null (no graph).
//            The small pictures only have the rows that stand for a library.
// Kinds of links: 0: i - j, 1: i -> j, 2: i o-o j, 3: i o-> j, 4: i <-> j, 5: i -o j; negative: from j to i
import { $, $$, LIBS, esc, libOf, load, state } from "./data.js"

const files = {}
const once = path => (files[path] ??= load(path))
export const picture = c => once(`graphs/${c.set.key}/${c.i}.json`)
export const small = kind => once(`small/${kind}.json`) // {key of the data set: picture of its default case}

export function stateOf(p, row) {
  if (p.learned[row]) return "ok"
  return p.learned[row] === null ? "none" : "unknown"
}
export const inPart = p => (p.at.length / 2 < p.n ? ", drawn in part" : "")

export function colorKey() {
  const direction = '<span style="--c:var(--off)">wrong direction</span>'
  return `<span style="--c:var(--ink)">right</span>${state.measure === "l" ? "" : direction}
    <span class="miss" style="--c:var(--soft)">missing</span><span style="--c:var(--wrong)">wrong</span>`
}

// [[i, j, kind, right | off | miss | wrong, id]] for a learned graph and the links it misses. Without row: the true graph
export function linksOf(p, row = null) {
  const [missing, changed, wrong] = row === null ? [[], [], []] : p.learned[row]
  const gone = new Set(missing)
  const other = new Map()
  for (let k = 0; k < changed.length; k += 2) other.set(changed[k], changed[k + 1])
  const links = []
  for (let k = 0; k < p.true.length / 3; k++) {
    const [i, j, kind] = p.true.slice(3 * k, 3 * k + 3)
    const how = gone.has(k) ? "miss" : other.has(k) && state.measure === "d" ? "off" : "right"
    links.push([i, j, other.get(k) ?? kind, how, `t${k}`])
  }
  for (let k = 0; k < wrong.length; k += 3) {
    const [i, j, kind] = wrong.slice(k, k + 3)
    links.push([i, j, kind, "wrong", `w${i}-${j}`])
  }
  return links
}

// The libraries that have a link of linksOf, and those that have it in another way
export function whoFinds(p, c, id) {
  const who = { right: [], off: [], miss: [], wrong: [] }
  for (const lib of LIBS) {
    const v = libOf(c, lib)
    if (!v || stateOf(p, v.row) !== "ok") continue
    const link = linksOf(p, v.row).find(l => l[4] === id)
    if (link) who[link[3]].push(lib)
  }
  return id[0] === "t" ? [who.right, who.off] : [who.wrong, []]
}

const odd = (_, i) => i % 2 === 1
const heightOf = p => Math.max(1, ...p.at.filter(odd)) // the width is 1000

// Where the drawing is in a box. It may be stretched a little to fill it.
function placeIn(p, width, height, pad = 16) {
  const w = width - 2 * pad
  const h = height - 2 * pad
  const high = heightOf(p)
  const scale = Math.min(w / 1000, h / high)
  const sx = Math.min(w / 1000, scale * 1.5)
  const sy = Math.min(h / high, scale * 1.5)
  return { sx, sy, x0: (width - 1000 * sx) / 2, y0: (height - high * sy) / 2 }
}

// A still picture. The lines keep their width in pixels, whatever the size.
export function mini(p, row = null) {
  const n = p.at.length / 2
  const r = n > 120 ? 9 : n > 50 ? 12 : n > 25 ? 15 : 20
  const paths = { miss: "", right: "", off: "", wrong: "" }
  for (const [i, j, , how] of linksOf(p, row))
    paths[how] += `M${p.at[2 * i]} ${p.at[2 * i + 1]}L${p.at[2 * j]} ${p.at[2 * j + 1]}`
  let dots = ""
  for (let i = 0; i < n; i++)
    dots += `M${p.at[2 * i] - r} ${p.at[2 * i + 1]}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`
  const links = Object.entries(paths).map(([how, d]) => d && `<path class="l ${how}" d="${d}"/>`)
  return `<svg class="mini" viewBox="-24 -24 1048 ${heightOf(p) + 48}" aria-hidden="true">${links.join("")}<path class="n" d="${dots}"/></svg>`
}

// A still picture at the place where Net would draw the graph
export function still(box, p, row) {
  const { sx, sy, x0, y0 } = placeIn(p, box.clientWidth, box.clientHeight)
  const high = heightOf(p)
  box.innerHTML = mini(p, row)
  const svg = box.firstChild
  svg.setAttribute("viewBox", `0 0 1000 ${high}`)
  svg.setAttribute("preserveAspectRatio", "none")
  svg.style.cssText = `left:${x0}px;top:${y0}px;width:${1000 * sx}px;height:${high * sy}px`
}

const SIGNS = ["–", "→", "o–o", "o→", "↔", "–o"]
const MARKS = [["", ""], ["", "a"], ["o", "o"], ["o", "a"], ["a", "a"], ["", "o"]] // at i and j; a: arrow, o: circle
const point = ([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`

// The end of a link at the variable at o; c is the middle of the curve
function endOf(o, c, mark, r, size) {
  const length = Math.hypot(o[0] - c[0], o[1] - c[1]) || 1
  const u = [(o[0] - c[0]) / length, (o[1] - c[1]) / length]
  const back = mark === "a" ? size : mark ? size * 0.9 : 0
  const tip = [o[0] - u[0] * r, o[1] - u[1] * r]
  const stop = [tip[0] - u[0] * back, tip[1] - u[1] * back]
  let d = ""
  if (mark === "a") {
    const side = [-u[1] * size * 0.5, u[0] * size * 0.5]
    d = `M${point(tip)}L${point([stop[0] + side[0], stop[1] + side[1]])}L${point([stop[0] - side[0], stop[1] - side[1]])}z`
  } else if (mark === "o") {
    const q = size * 0.42
    d = `M${point([(tip[0] + stop[0]) / 2 - q, (tip[1] + stop[1]) / 2])}a${q} ${q} 0 1 0 ${2 * q} 0a${q} ${q} 0 1 0 ${-2 * q} 0`
  }
  return { stop, d }
}

// A large graph that fills its element. show(picture, row) changes to another graph; links that stay do not move.
// A tap on a link calls onpick({ text, id }), on a variable onpick({ text }), and next to them onpick(null).
export class Net {
  constructor(el, onpick) {
    Object.assign(this, { el, onpick, edges: new Map() })
    el.classList.add("net")
    el.innerHTML = '<svg><g class="es"></g><g class="ns"></g><g class="ts"></g></svg>'
    this.svg = $("svg", el)
    const target = e => e.target.closest("[data-e], [data-n]")
    new ResizeObserver(() => this.p && this.place()).observe(el)
    this.svg.addEventListener("click", e => {
      const x = target(e)
      this.pick(this.kept && x === this.picked ? null : x)
    })
    this.svg.addEventListener("pointerover", e => e.pointerType !== "touch" && !this.kept && this.light(target(e)))
    this.svg.addEventListener("pointerleave", () => !this.kept && this.light(null))
  }

  pick(x) {
    this.kept = !!x
    this.light(x)
  }

  light(x) {
    const { p, edges } = this
    const fading = x?.dataset.e && !edges.has(x.dataset.e)
    if (!this.at || x === this.picked || fading) return
    this.picked = x
    this.el.classList.toggle("lit", !!x)
    const name = i => p.names?.[i] ?? `variable ${i + 1}`
    const on = new Set()
    let info = null
    if (x?.dataset.e) {
      const [i, j, kind, , id] = edges.get(x.dataset.e).link
      const [from, to] = kind < 0 ? [j, i] : [i, j]
      on.add(i).add(j)
      info = { text: `${name(from)} ${SIGNS[Math.abs(kind)]} ${name(to)}`, id }
    } else if (x) {
      const i = +x.dataset.n
      on.add(i)
      info = { text: name(i) }
      for (const { link } of edges.values()) if (link[0] === i || link[1] === i) on.add(link[0]).add(link[1])
    }
    for (const { g, link } of edges.values()) {
      const chosen = x && (x.dataset.e ? g === x : link[0] === +x.dataset.n || link[1] === +x.dataset.n)
      g.classList.toggle("on", !!chosen)
    }
    $$(".ns > *", this.svg).forEach((c, i) => c.classList.toggle("on", on.has(i)))
    this.placeNames(on)
    this.onpick?.(info)
  }

  show(p, row = null) {
    const fresh = p !== this.p
    this.kept = false
    if (this.picked) this.light(null)
    this.p = p
    if (fresh) {
      this.edges.clear()
      $(".es", this.svg).innerHTML = ""
      $(".ns", this.svg).innerHTML = Array.from(
        { length: p.at.length / 2 },
        (_, i) => `<g data-n="${i}"><circle class="hit"/><circle class="v"/></g>`,
      ).join("")
    }
    const links = linksOf(p, row)
    const ids = new Set(links.map(l => l[4]))
    for (const [id, { g }] of this.edges)
      if (!ids.has(id)) {
        this.edges.delete(id)
        g.classList.add("go")
        setTimeout(() => g.remove(), 350)
      }
    for (const link of links) {
      const [, , , how, id] = link
      if (!this.edges.has(id)) this.edges.set(id, { g: this.addLink(id, how, fresh) })
      const edge = this.edges.get(id)
      edge.link = link
      edge.g.setAttribute("class", how + (edge.g.classList.contains("go") ? " go" : ""))
    }
    this.place()
  }

  addLink(id, how, fresh) {
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g")
    g.dataset.e = id
    g.innerHTML = '<path class="hit"/><path class="line"/><path class="m"/><path class="m"/>'
    $(".es", this.svg)[how === "wrong" ? "append" : "prepend"](g)
    if (!fresh) {
      g.classList.add("go")
      requestAnimationFrame(() => requestAnimationFrame(() => g.classList.remove("go")))
    }
    return g
  }

  place() {
    const { p, el } = this
    const w = (this.w = el.clientWidth)
    const h = (this.h = el.clientHeight)
    const n = p.at.length / 2
    if (!w || !h) return
    const { sx, sy, x0, y0 } = placeIn(p, w, h)
    const at = (this.at = Array.from({ length: n }, (_, i) => [x0 + p.at[2 * i] * sx, y0 + p.at[2 * i + 1] * sy]))
    const r = (this.r = Math.max(2.2, Math.min(7, Math.sqrt((w * h) / n) / 11)))
    const size = Math.max(3.5, Math.min(8, r * 1.5))
    this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`)
    $$(".ns > *", this.svg).forEach((g, i) => {
      g.setAttribute("transform", `translate(${point(at[i])})`)
      g.firstChild.setAttribute("r", Math.max(9, r + 4))
      g.lastChild.setAttribute("r", r.toFixed(1))
    })
    for (const { g, link: [i, j, kind] } of this.edges.values()) {
      const [a, b] = kind < 0 ? [at[j], at[i]] : [at[i], at[j]]
      const [markA, markB] = MARKS[Math.abs(kind)]
      const [dx, dy] = [b[0] - a[0], b[1] - a[1]]
      const length = Math.hypot(dx, dy) || 1
      const bend = Math.min(16, length * 0.07) * (i % 2 ? 1 : -1)
      const c = [(a[0] + b[0]) / 2 - (dy / length) * bend, (a[1] + b[1]) / 2 + (dx / length) * bend]
      const start = endOf(a, c, markA, r, size)
      const end = endOf(b, c, markB, r, size)
      const line = `M${point(start.stop)}Q${point(c)} ${point(end.stop)}`
      const [hit, stroke, first, second] = g.children
      hit.setAttribute("d", line)
      stroke.setAttribute("d", line)
      first.setAttribute("d", start.d)
      first.setAttribute("class", `m ${markA}`)
      second.setAttribute("d", end.d)
      second.setAttribute("class", `m ${markB}`)
    }
    this.placeNames(new Set())
  }

  // Names where there is room; the ones in on always, and then only those
  placeNames(on) {
    const { p, at, r, w, h } = this
    if (!p.names && !on.size) return void ($(".ts", this.svg).innerHTML = "")
    const nameOf = i => p.names?.[i] ?? String(i + 1)
    const taken = at.map(([x, y]) => [x - r, y - r, x + r, y + r])
    const order = on.size ? on : at.keys()
    const out = []
    for (const i of order) {
      const name = nameOf(i)
      const tw = name.length * 6.6 + 4
      const [x, y] = at[i]
      const spots = [[x - tw / 2, y - r - 14], [x - tw / 2, y + r + 2], [x + r + 3, y - 6], [x - r - 3 - tw, y - 6]]
      let free = spots.find(
        ([a, b]) =>
          a > 0 && b > 0 && a + tw < w && b + 12 < h &&
          taken.every(t => a + tw < t[0] || a > t[2] || b + 12 < t[1] || b > t[3]),
      )
      if (!free && on.has(i)) free = [Math.max(2, Math.min(w - tw - 2, spots[0][0])), Math.max(2, spots[0][1])]
      if (!free) continue
      const [a, b] = free
      taken.push([a, b, a + tw, b + 12])
      out.push(`<text class="${on.has(i) ? "on" : ""}" x="${(a + tw / 2).toFixed(1)}" y="${(b + 10).toFixed(1)}">${esc(name)}</text>`)
    }
    $(".ts", this.svg).innerHTML = out.join("")
  }
}
