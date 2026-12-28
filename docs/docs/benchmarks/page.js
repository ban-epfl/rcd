// The page: the map stays on the screen, the data sets scroll next to it (or below it on a phone), and the map follows
import {
  $, $$, KINDS, LIBRARIES, LIBS, TOOLS,
  all, count, defaultCase, esc, f, libLabel, libOf, secs, setsOf,
} from "./data.js"
import { Net, colorKey, inPart, mini, picture, small, stateOf, still, whoFinds } from "./graph.js"
import { MapChart } from "./map.js"
import { drawGenes, link, measureSwitch, open, options, segment, select } from "./panel.js"

const page = $(".bench")
const side = $(".side")
const index = $(".index")
const phone = matchMedia("(max-width: 899px)")
const calmReader = matchMedia("(prefers-reduced-motion: reduce)")

let kind = 0
let lib = "rcd" // the library whose graphs are shown
let sheets = [] // one for each data set of this kind, in the order on the page
let active = -1 // the one the map shows; -1: all data sets
let pictures = {} // the small ones of this kind

const map = new MapChart($(".chart"), choose)
const caseOf = sheet => sheet.set.cases[sheet.at]

function choose(library) {
  lib = library
  draw()
}

function draw() {
  drawMap()
  hold(() => {
    drawAll()
    sheets.forEach(drawSheet)
  })
}

// Lines of text come and go above the active data set; it stays where it is
let holding = false
function hold(change) {
  if (holding) return change()
  holding = true
  const el = sheets[active]?.el
  const y = el?.getBoundingClientRect().top
  change()
  const moved = el ? el.getBoundingClientRect().top - y : 0
  if (Math.abs(moved) > 1) scrollBy(0, moved)
  places = null
  holding = false
}

// The map, and above it the library that is chosen

function drawMap() {
  const sheet = sheets[active]
  const c = sheet && caseOf(sheet)
  const here = c ? Object.fromEntries(LIBS.map(l => [l, libOf(c, l)])) : all(kind).values
  const v = here[lib]
  map.only(null)
  map.draw(here, lib)

  $(".read .spot").classList.toggle("r", lib === "rcd")
  $(".who > span").textContent = libLabel(lib)
  $(".who select").innerHTML = options(LIBS.filter(l => here[l] || l === lib).map(l => [l, libLabel(l)]), lib)
  const algorithm = !v ? "" : c ? TOOLS[v.tool].name : v.names.join(", ")
  const version = LIBRARIES[lib][0]
  $(".what").textContent = !v ? "no result" : algorithm === libLabel(lib) ? version : algorithm
  $(".num.f1").innerHTML = !v || v.sec === null ? "" : `<i>F1</i> ${f(v.f1)}`
  $(".num.sec").textContent = !v ? "" : v.sec === null ? "no graph" : secs(v.sec)
  $(".where").textContent = c ? sheet.set.name + (c.name.length < 13 ? `, ${c.name}` : "") : "All"
}

// Short facts below a graph

const keyLine = () => `<p class="key">${colorKey()}</p>`
const learnedBy = () => `Learned by ${libLabel(lib)}`

// All data sets of this kind, as small pictures

function drawAll() {
  const { cases } = all(kind)
  const el = $(".all")
  $(".mean", el).textContent = `Mean over ${cases.length} settings`
  $(".by", el).textContent = learnedBy()
  $(".key", el).outerHTML = keyLine()
  for (const button of $$(".tiles button", el)) {
    const { set } = sheets[button.dataset.go]
    const p = pictures[set.key]
    const v = libOf(set.cases[defaultCase(set)], lib)
    const how = v ? stateOf(p, v.row) : ""
    const word = { ok: "", none: "no graph" }[how] ?? "no result"
    button.className = word && "pale"
    button.innerHTML = `${mini(p, how === "ok" ? v.row : null)}<span>${esc(set.name)}${word && `<br>${word}`}</span>`
  }
}

// One data set. Near the screen it is a graph that can be tapped, further away a still picture at the same place.

async function drawSheet(sheet) {
  const turn = ++sheet.turn
  const c = caseOf(sheet)
  const v = libOf(c, lib)
  const usual = sheet.at === defaultCase(sheet.set)
  const p = sheet.near ? await picture(c) : usual ? pictures[sheet.set.key] : sheet.picture
  if (turn === sheet.turn && sheet.el.isConnected) hold(() => fillSheet(sheet, c, v, p))
}

function fillSheet(sheet, c, v, p) {
  const how = v ? stateOf(p, v.row) : "none here"
  const known = how !== "unknown"
  const learned = how === "ok" ? v.row : null
  sheet.picture = p
  $(".pic", sheet.el).classList.toggle("pale", how !== "ok" && known)
  const { cite } = sheet.set
  $(".sheet-facts", sheet.el).innerHTML = `${count(c.n)} variables, ${count(c.links)} edges${inPart(p)}${cite ? `, from ${link(cite.url, cite.short)}` : ""}`
  $(".say", sheet.el).textContent = known ? sayWhy(how, v) : ""
  $(".by", sheet.el).textContent = how === "ok" || !known ? learnedBy() : "True graph"
  const failed = v?.failed && v.sec !== null ? `<p class="facts">${v.failed} of ${v.runs.length} runs did not finish</p>` : ""
  sheet.words = (how === "ok" || !known ? keyLine() : "") + failed
  $(".foot", sheet.el).innerHTML = sheet.words
  if (!sheet.near) {
    sheet.net?.el.remove()
    sheet.net = null
    sheet.row = learned
    freeze(sheet)
    return
  }
  if (!sheet.net) {
    const box = document.createElement("div")
    $(".still", sheet.el).after(box)
    sheet.net = new Net(box, link => showLink(sheet, link))
  }
  sheet.net.show(p, learned)
  $(".still", sheet.el).innerHTML = ""
}

function sayWhy(how, v) {
  const name = libLabel(lib)
  if (how === "none here") return `${name}: no result`
  if (how === "none") return v.sec === null ? `${name} did not finish` : `${name} did not finish this run`
  return ""
}

// The still pictures are drawn one after the other, the closest first, so that a tap answers at once
const waiting = new Set()
function freeze(sheet) {
  if (!waiting.size) setTimeout(freezeNext)
  waiting.add(sheet)
}
function freezeNext() {
  const far = sheet => Math.abs(sheets.indexOf(sheet) - active)
  const [sheet] = [...waiting].sort((a, b) => far(a) - far(b))
  if (sheet.el.isConnected && !sheet.near) still($(".still", sheet.el), sheet.picture, sheet.row)
  waiting.delete(sheet)
  if (waiting.size) setTimeout(freezeNext, 4)
}

// A tapped link: the libraries that have it, in words below the graph and as the strong dots on the map
function showLink(sheet, link) {
  const foot = $(".foot", sheet.el)
  sheet.el.classList.toggle("asking", !!link)
  map.only(null)
  if (!link) return void (foot.innerHTML = sheet.words)
  if (!link.id) return void (foot.innerHTML = `<p><b>${esc(link.text)}</b></p>`)
  const [have, other] = whoFinds(sheet.net.p, caseOf(sheet), link.id)
  const names = libs => libs.map(libLabel).join(", ") || "none"
  const found = link.id[0] === "t" ? `found by ${names(have)}` : `is wrong, found by ${names(have)}`
  foot.innerHTML = `<p><b>${esc(link.text)}</b> ${found}${other.length ? `. Other direction: ${names(other)}` : ""}</p>`
  if (sheet === sheets[active]) map.only(have)
}

// Scrolling. The data set in the middle of the free part of the screen is the active one, and it stays the active one
// until the next one is well past the middle.

let places = null // where everything is on the page; measured again after a change
function measure() {
  const top = el => el.getBoundingClientRect().top + scrollY
  places ??= {
    sheets: sheets.map(sheet => top(sheet.el)),
    kinds: top($(".kinds")),
    side: top($(".book")) + (phone.matches ? index.offsetHeight : 0),
    sideHeight: side.offsetHeight,
    sideStuck: parseFloat(getComputedStyle(side).top), // where the map stays while the page moves
  }
  return places
}
// The top of the free part of the screen, now or while the map is stuck
function freeTop(stuck = false) {
  const { side, sideHeight, sideStuck } = measure()
  if (!phone.matches) return sideStuck
  return (stuck ? sideStuck : Math.max(sideStuck, side - scrollY)) + sideHeight
}
const middle = top => top + (innerHeight - top) * 0.42
const home = () => (phone.matches ? measure().kinds : 0)

let moving = false
let jumping = false
let lastChange = 0
let nextLook, rest, frame
function follow() {
  frame = null
  clearTimeout(nextLook)
  if (!sheets.length || jumping) return
  const y = middle(freeTop())
  const tops = measure().sheets.map(top => top - scrollY)
  const i = tops.findLastIndex(top => top <= y)
  if (i === active || (i > active ? tops[i] > y - 28 : tops[active] < y + 28)) return
  const wait = lastChange + 170 - performance.now()
  if (wait > 0) nextLook = setTimeout(follow, wait)
  else activate(i)
}
function atRest() {
  jumping = false
  moving = false
  follow()
  swap()
}
addEventListener("scroll", () => {
  moving = true
  clearTimeout(rest)
  rest = setTimeout(atRest, 140)
  frame ??= requestAnimationFrame(follow)
}, { passive: true })

function activate(i) {
  lastChange = performance.now()
  if (sheets[active]?.net?.kept) sheets[active].net.pick(null)
  active = i
  $$(".sheet").forEach((el, k) => el.classList.toggle("on", k === i + 1))
  $("[aria-current]", index)?.removeAttribute("aria-current")
  const button = index.children[i + 1]
  button.setAttribute("aria-current", "true")
  index.scrollTo({
    left: button.offsetLeft - index.clientWidth / 2 + button.offsetWidth / 2,
    top: button.offsetTop - index.clientHeight / 2,
    behavior: calmReader.matches ? "auto" : "smooth",
  })
  drawMap()
}

function jump(i) {
  let y = home()
  if (i >= 0) {
    const { top, height } = sheets[i].el.getBoundingClientRect()
    const free = freeTop(true)
    const fits = height <= middle(free) - free + 60
    y = Math.floor(scrollY + top - (fits ? middle(free) - height / 2 : free)) + (phone.matches ? 3 : 0) // its line is under that of the map
  }
  const far = Math.abs(y - scrollY)
  if (far > 2) {
    jumping = true
    clearTimeout(rest)
    rest = setTimeout(atRest, 900)
  }
  if (i !== active) activate(i)
  scrollTo({ top: y, behavior: calmReader.matches || far > 1.6 * innerHeight ? "auto" : "smooth" })
}

// While the page moves there are only still pictures; graphs that can be tapped take their place once it rests
const watch = new IntersectionObserver(entries => {
  for (const { target, isIntersecting } of entries) {
    const sheet = sheets[target.dataset.i]
    if (sheet?.el === target) sheet.close = isIntersecting
  }
  if (!moving) swap()
}, { rootMargin: "35% 0px" })
function swap() {
  for (const sheet of sheets)
    if (sheet.near !== sheet.close) {
      sheet.near = sheet.close
      drawSheet(sheet)
    }
}

// Building the page for one kind of data

function sheetHtml({ set }, i) {
  const c = set.cases[defaultCase(set)]
  const p = pictures[set.key]
  const height = Math.round(Math.max(...p.at.filter((_, k) => k % 2)) * 1.12) + 50
  const most = c.n < 10 ? "small" : c.n < 30 ? "middle" : ""
  return `<section class="sheet set" data-i="${i}"><h2><button class="under">${esc(set.name)}</button></h2>
    <p class="facts sheet-facts"></p><div class="case"><div class="setting"></div><span class="by"></span></div>
    <div class="pic ${most}" style="--high:${height}"><div class="still"></div><p class="say"></p></div><div class="foot"></div></section>`
}

function allHtml() {
  const many = sheets.length
  const columns = many < 5 ? 2 : many < 10 ? 3 : many < 17 || phone.matches ? 4 : 6
  const tiles = sheets.map((_, i) => `<button data-go="${i}"></button>`)
  return `<section class="sheet all"><h2>All</h2><p class="facts mean"></p><div class="guide"><span class="by"></span><p class="key"></p></div>
    <div class="tiles" style="--columns:${columns}">${tiles.join("")}</div></section>`
}

// The settings of a data set: numbers of rows next to each other, anything longer as a list
function settings(sheet) {
  const { el, set } = sheet
  const pick = i => {
    sheet.at = +i
    drawSheet(sheet)
    if (sheets[active] === sheet) drawMap()
    else jump(sheets.indexOf(sheet))
  }
  const box = $(".setting", el)
  if (set.cases.length === 1) {
    box.innerHTML = `<span class="word">${esc(set.cases[0].name)}</span>`
  } else if (set.cases.every(c => / rows$/.test(c.name) && c.name.length < 13)) {
    box.innerHTML = '<div></div><span class="word">rows</span>'
    segment(box.firstChild, set.cases.map((c, i) => [i, c.name.replace(" rows", "")]), () => sheet.at, pick)
  } else {
    box.innerHTML = select("Setting", set.cases.map((c, i) => [i, c.name]), sheet.at)
    $("select", box).onchange = e => pick(e.target.value)
  }
}

let turn = 0
async function show(k) {
  const now = ++turn
  const loaded = await small(k)
  if (now !== turn) return
  kind = k
  pictures = loaded
  watch.disconnect()
  jumping = false
  const size = set => set.cases[defaultCase(set)].n
  sheets = setsOf(k)
    .sort((a, b) => size(a) - size(b))
    .map(set => ({ set, at: defaultCase(set), turn: 0, near: false, close: false }))

  side.append($(".controls"))
  index.innerHTML = ["All", ...sheets.map(sheet => esc(sheet.set.name))]
    .map((name, i) => `<button data-go="${i - 1}">${name}</button>`)
    .join("")
  $(".sheets").innerHTML = allHtml() + sheets.map(sheetHtml).join("")
  $$(".set").forEach((el, i) => {
    const sheet = sheets[i]
    sheet.el = el
    $("h2 button", el).onclick = () => open("set", sheet.set.key, sheet.at)
    settings(sheet)
  })
  markMeasure = measureSwitch($(".measure"))
  placeControls()
  places = null
  if (scrollY > home()) scrollTo(0, home())
  index.scrollTo(0, 0)
  active = -1
  activate(-1)
  draw()
  $$(".set").forEach(el => watch.observe(el))
}

// On a phone the switch and "How it was run" are not in the part that stays on the screen
function placeControls() {
  if (phone.matches) $(".all .mean")?.after($(".controls"))
  else side.append($(".controls"))
}
phone.onchange = placeControls

let width = innerWidth
addEventListener("resize", () => {
  if (innerWidth === width) return
  width = innerWidth
  for (const sheet of sheets) if (sheet.picture && !sheet.near) drawSheet(sheet)
  follow()
})
new ResizeObserver(() => (places = null)).observe(page)

let markMeasure
addEventListener("measure", () => {
  markMeasure()
  draw()
})
$(".book").addEventListener("click", e => {
  const button = e.target.closest("[data-go]")
  if (button) jump(+button.dataset.go)
})
$(".who select").onchange = e => choose(e.target.value)
$(".what").onclick = () => open("lib", lib)
$(".how").onclick = () => open("how")

const kinds = $(".kinds")
let tab = 0
segment(kinds, KINDS.map((name, i) => [i, name]), () => tab, k => {
  tab = +k
  show(tab)
  const button = kinds.children[tab]
  kinds.scrollTo({ left: button.offsetLeft - kinds.clientWidth / 2 + button.clientWidth / 2, behavior: "smooth" })
})
history.scrollRestoration = "manual"
drawGenes($(".genes-part"))
show(0)
