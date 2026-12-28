// The map: every library is a dot. Higher is more accurate, further left is faster.
import { $, $$, LIBS, f, libLabel, measureName, secs } from "./data.js"

const LOW = -2.15
const HIGH = Math.log10(900)
const TICKS = [[0.01, "0.01 s"], [0.1, "0.1 s"], [1, "1 s"], [10, "10 s"], [60, "1 min"], [600, "10 min"]]
const LINES = [0, 0.25, 0.5, 0.75, 1]
const HALF = 22 // half the size of a dot with the space around it that can be tapped

const overlap = (a, b) => a[2] >= b[0] && a[0] <= b[2] && a[3] >= b[1] && a[1] <= b[3]

// Places for a name of size w x h around a dot, the closest first, and the point of such a place that is closest to the dot
const AWAY = [20, 28, 36, 44].flatMap(far => Array.from({ length: 16 }, (_, k) => [far * Math.cos((k * Math.PI) / 8), far * Math.sin((k * Math.PI) / 8)]))
const around = (p, w, h) =>
  AWAY.map(([x, y]) => {
    const left = p.x + x - (x < -1 ? w : x > 1 ? 0 : w / 2)
    const top = p.y + y - h / 2
    return [left, top, left + w, top + h]
  })
const end = (p, b) => [Math.min(b[2], Math.max(b[0], p.x)), Math.min(b[3], Math.max(b[1], p.y))]

export class MapChart {
  constructor(el, onpick) {
    this.el = el
    el.innerHTML = '<div class="back"></div>'
    this.dots = Object.fromEntries(LIBS.map(lib => [lib, this.dot(lib)]))
    el.addEventListener("click", e => {
      const lib = this.nearest(e)
      if (lib && lib !== this.picked) onpick(lib)
    })
    const redraw = () => this.values && this.draw(this.values, this.picked)
    new ResizeObserver(redraw).observe(el)
    document.fonts.ready.then(redraw)
  }

  dot(lib) {
    const dot = document.createElement("button")
    dot.className = `dot gone ${lib === "rcd" ? "r" : ""}`
    dot.dataset.l = lib
    dot.setAttribute("aria-label", libLabel(lib))
    dot.innerHTML = "<u></u><i></i><span></span>"
    this.el.append(dot)
    return dot
  }

  x(sec) {
    const place = (Math.log10(Math.min(900, Math.max(sec, 0.0072))) - LOW) / (HIGH - LOW)
    return 10 + (this.width - this.zone - 22) * place
  }
  y(f1) {
    return 34 + (this.height - 62) * (1 - f1)
  }

  // values: {library: a value of libOf or all}, picked: a library
  draw(values, picked) {
    Object.assign(this, { values, picked, width: this.el.clientWidth, height: this.el.clientHeight })
    if (!this.width || !this.height) return
    const shown = LIBS.filter(lib => values[lib])
    const lost = shown.filter(lib => values[lib].sec === null)
    this.zone = this.width < 560 || !lost.length ? 70 : 118 // at the right, for libraries without any graph
    this.drawBack(lost.length > 0)

    this.points = shown.map(lib => {
      const v = values[lib]
      const r = lib === "rcd" ? 13 : 8
      return v.sec === null ? { lib, v, r, x: this.width - this.zone + 18 } : { lib, v, r, x: this.x(v.sec), y: this.y(v.f1) }
    })
    this.placeLost(this.points.filter(p => p.v.sec === null))
    for (const lib of LIBS) {
      this.dots[lib].classList.toggle("gone", !values[lib])
      this.dots[lib].classList.toggle("on", lib === picked)
      this.dots[lib].tabIndex = values[lib] ? 0 : -1
    }
    for (const { lib, v, x, y } of this.points) {
      const dot = this.dots[lib]
      dot.style.left = x + "px"
      dot.style.top = y + "px"
      dot.dataset.tip = `<b>${libLabel(lib)}</b><br>${v.sec === null ? "no graph" : `F1 ${f(v.f1)}<br>${secs(v.sec)}`}`
      $("span", dot).textContent = libLabel(lib)
    }
    this.placeNames()
  }

  drawBack(someLost) {
    const ticks = TICKS.filter(([sec]) => this.width > 560 || ![0.1, 10, 60].includes(sec))
    const across = LINES.map(v => {
      const top = `style="top:${this.y(v)}px"`
      return `<div class="grid h" ${top}></div>` + (v ? `<span class="tick y" ${top}>${v}</span>` : "")
    })
    const down = ticks.map(([sec, text]) => {
      const x = this.x(sec)
      const side = sec === 600 ? `right:${this.width - x + 5}px` : `left:${x}px`
      return `<div class="grid v" style="left:${x}px"></div><span class="tick x" style="${side}">${text}</span>`
    })
    $(".back", this.el).innerHTML =
      across.join("") +
      down.join("") +
      `<span class="axis">${measureName()}</span>` +
      (someLost ? `<div class="never" style="width:${this.zone}px"><span>no graph</span></div>` : "")
  }

  // The libraries without a graph are below each other, rcd at the bottom with more room
  placeLost(points) {
    points.sort((a, b) => (b.lib === "rcd") - (a.lib === "rcd"))
    const more = points[0]?.lib === "rcd" ? 5 : 0
    const step = Math.min(24, (this.height - 74 - more) / Math.max(1, points.length - 1))
    points.forEach((p, k) => (p.y = this.height - 38 - step * k - (k ? more : 0)))
  }

  // The name is next to the dot, where nothing else is. Without room there it is further away, with a line to the dot, or left out.
  placeNames() {
    const box = this.el.getBoundingClientRect()
    const dots = this.points.map(p => [p.x - p.r, p.y - p.r, p.x + p.r, p.y + p.r])
    const taken = [...dots]
    for (const text of $$(".tick, .axis, .never span", this.el)) {
      const r = text.getBoundingClientRect()
      taken.push([r.left - box.left, r.top - box.top, r.right - box.left, r.bottom - box.top])
    }
    const first = p => (p.lib === this.picked ? 2 : 0) + (p.lib === "rcd" ? 1 : 0)
    for (const p of [...this.points].sort((a, b) => first(b) - first(a) || b.v.f1 - a.v.f1)) {
      const name = $("span", this.dots[p.lib])
      const line = $("u", this.dots[p.lib])
      name.style.display = ""
      line.style.width = 0
      const w = name.offsetWidth
      const h = name.offsetHeight
      const r = p.r + (p.lib === this.picked ? 7 : 3)
      const spots = [
        [r, -h / 2], [-r - w, -h / 2], [-w / 2, -r - h], [-w / 2, r],
        [r * 0.7, -r * 0.7 - h * 0.8], [-r * 0.7 - w, -r * 0.7 - h * 0.8], [r * 0.7, r * 0.5], [-r * 0.7 - w, r * 0.5],
      ].map(([x, y]) => [p.x + x, p.y + y, p.x + x + w, p.y + y + h])
      const edge = p.v.sec === null || !$(".never", this.el) ? this.width : this.width - this.zone
      const inside = (b, right) => b[0] > 1 && b[1] > 1 && b[2] < right && b[3] < this.height - 4
      const isFree = b => inside(b, edge) && !taken.some(t => overlap(b, t))
      let free = spots.find(isFree)
      if (!free && p.v.sec !== null) {
        const others = taken.filter(t => !overlap(t, [p.x - p.r, p.y - p.r, p.x + p.r, p.y + p.r]))
        const clear = b => {
          const [x, y] = end(p, b)
          return [0.2, 0.4, 0.6, 0.8].every(k => !others.some(t => overlap([p.x + k * (x - p.x), p.y + k * (y - p.y), p.x + k * (x - p.x), p.y + k * (y - p.y)], t)))
        }
        free = around(p, w, h).find(b => isFree(b) && clear(b))
        if (free) {
          const [x, y] = end(p, free)
          line.style.width = Math.hypot(x - p.x, y - p.y) + "px"
          line.style.rotate = Math.atan2(y - p.y, x - p.x) + "rad"
        }
      }
      if (!free && (first(p) || p.v.sec === null)) free = spots.find(b => inside(b, this.width) && !dots.some(t => overlap(b, t)))
      if (!free) {
        name.style.display = "none"
        continue
      }
      name.style.left = HALF + free[0] - p.x + "px"
      name.style.top = HALF + free[1] - p.y + "px"
      taken.push(free)
    }
  }

  // The dot that is meant by a click. Dots on top of each other take turns.
  nearest(e) {
    const own = e.target.closest(".dot")?.dataset.l
    if (!e.detail || e.target.tagName === "SPAN") return own // from the keyboard, or on a name
    const box = this.el.getBoundingClientRect()
    const far = p => Math.hypot(p.x - e.clientX + box.left, p.y - e.clientY + box.top)
    const near = this.points.filter(p => far(p) < 26).sort((a, b) => far(a) - far(b))
    const close = near.filter(p => far(p) < far(near[0]) + 7)
    return close[(close.findIndex(p => p.lib === this.picked) + 1) % close.length]?.lib
  }

  // Only these libraries stay strong: the ones that have a tapped link. null: all
  only(libs) {
    this.el.classList.toggle("asked", !!libs)
    for (const lib of LIBS) this.dots[lib].classList.toggle("has", !!libs?.includes(lib))
  }
}
