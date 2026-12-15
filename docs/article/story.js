import { film } from './film.js'
import { walkthrough } from "./geometry.js"
import { $, $$, esc, signed, span, pct, tabs, load, lines, legend, watchSize, axis } from './shared.js'
import { comparisons, models, ranks, directions, repeatability, reconstruction } from './results.js'
import { cases } from './units.js'
import { training, specificity } from './training.js'

const menu = $('#contents')
const rail = $('.rail')
$('nav', rail).append($('.menu ul', menu).cloneNode(true))
let currentLink
const sections = $$('.rail nav a').map(link => [link, $(link.hash)])
document.addEventListener('click', event => {
  if (!event.target.closest('#contents summary')) menu.open = false
})
document.addEventListener('keydown', event => {
  if (menu.open && event.key === 'Escape') { menu.open = false; $('summary', menu).focus() }
})
function reading() {
  const height = document.documentElement.scrollHeight - innerHeight
  $('#progress').style.transform = 'scaleX(' + Math.min(1, scrollY / Math.max(1, height)) + ')'
  const current = scrollY >= height-2 ? sections.at(-1) :
    sections.filter(([, section]) => section.getBoundingClientRect().top < 145).at(-1)
  const link = current?.[0]
  if (link === currentLink) return
  currentLink?.removeAttribute('aria-current')
  currentLink = link
  if (!link) return
  link.setAttribute('aria-current', 'location')
  const bounds = rail.getBoundingClientRect()
  const item = link.getBoundingClientRect()
  if (item.top < bounds.top || item.bottom > bounds.bottom) {
    rail.scrollTop += item.top - bounds.top - rail.clientHeight / 2
  }
}
addEventListener('scroll', reading, {passive:true})
new ResizeObserver(reading).observe(document.body)
reading()

// Keep the derivation in readable TeX in the article source. Typeset each
// disclosure once, when opened, including direct links to an individual step.
function prepareDerivations() {
  if (window.katex) {
    for (const el of $$('#footprint .math-line, #footprint .math-inline')) {
      katex.render(el.textContent, el, {displayMode: el.classList.contains('math-line')})
    }
  }
  for (const step of $$('.derivation')) {
    function typeset() {
      if (!step.open || !window.katex) return
      for (const el of $$('.math-line, .math-inline', step)) {
        katex.render(el.textContent, el, {displayMode: el.classList.contains('math-line')})
      }
      step.removeEventListener('toggle', typeset)
    }
    step.addEventListener('toggle', typeset)
    if (location.hash === '#' + step.id) step.open = true
    typeset()
  }
}
if (document.readyState === 'loading' || !window.katex) {
  document.addEventListener('DOMContentLoaded', prepareDerivations, {once:true})
} else prepareDerivations()

// Keep the finite-step probability changes distinct from the first-order
// equation above the figure. Normalizing bar lengths only affects display.
async function footprintView(figure) {
  const {probes} = await load('footprint')
  const maximum = Math.max(...probes.map(p => Math.abs(p.after-p.before)))
  $('tbody', figure).innerHTML = probes.map(({prefix,token,before,after},i) => {
    const delta = after-before
    return '<tr class="' + (delta>0?'rise':'fall') + '" style="--delay:' + (1.55+i*.31) +
      's;--bar:' + 48*Math.abs(delta)/maximum + '%">' +
      '<td><code>' + esc(prefix) + '<mark>' + span(token) + '</mark></code></td>' +
      '<td>' + pct(before,2) + '</td><td>' + pct(after,2) + '</td>' +
      '<td><span class="delta-line"><i aria-hidden="true"></i><b>' + signed(delta*100,2) +
      ' pp</b></span></td></tr>'
  }).join('')
  $('.footprint-demo',figure).hidden = false
  const enter = new IntersectionObserver(([entry]) => {
    if (entry.intersectionRatio < .35) return
    enter.disconnect()
    figure.classList.add('playing')
  }, {threshold:.35})
  enter.observe(figure)
  $('#replay-views').onclick = () => {
    enter.disconnect()
    figure.classList.remove('playing')
    void figure.offsetWidth
    figure.classList.add('playing')
  }
}

function introduceFootprint() {
  const basis = $('.basis'), note = $('#basis-note')
  function explain(show) {
    note.hidden = !show
    basis.setAttribute('aria-expanded', show)
    if (show) {
      note.style.left = Math.min(basis.offsetLeft, basis.parentElement.clientWidth - note.offsetWidth) + 'px'
      note.style.top = basis.offsetTop + basis.offsetHeight + 'px'
    }
  }
  basis.onpointerenter = e => { if (e.pointerType === 'mouse') explain(true) }
  basis.onpointerleave = e => { if (e.pointerType === 'mouse') explain(false) }
  basis.onfocus = () => { if (basis.matches(':focus-visible')) explain(true) }
  basis.onblur = () => explain(false)
  basis.onclick = e => explain(e.pointerType === 'touch' ? note.hidden : true)
  document.addEventListener('keydown', e => { if (e.key === 'Escape') explain(false) })
  document.addEventListener('pointerdown', e => { if (e.target !== basis) explain(false) })
  window.addEventListener('resize', () => explain(false))
}
introduceFootprint()

const tokenNames = ['Space', 'Digit', '#']
const code = (left, mid, right) => esc(left) + '<mark>' + span(mid) + '</mark>' + esc(right)

// Each entry is an actual greedy decode through EOS at the selected SGD rate.
async function opening(box) {
  const {rates, examples} = await load('opening')
  const rate = $('#steer-rate', box), sign = $('#steer-sign', box)
  const digits = $('#digits', box)
  let behavior = 0, digit = 0, random = false

  function slider(input, names) {
    const stops = input.nextElementSibling
    names.forEach((name, i) => {
      const button = document.createElement('button')
      button.textContent = name
      button.onclick = () => { input.value = i; draw() }
      stops.append(button)
    })
    input.oninput = draw
    return () => {
      const index = input.valueAsNumber
      input.setAttribute('aria-valuetext', names[index])
      $$('button', stops).forEach((button, i) => button.setAttribute('aria-pressed', i === index))
      return index
    }
  }
  const rateIndex = slider(rate, rates.map(n => n + '×'))
  const signIndex = slider(sign, ['− Subtract', '+ Amplify'])

  function renderRun(run, label, value, target, {text, p}) {
    $('.run-head strong', run).textContent = label
    $('.run-head span', run).textContent = value
    const pre = $('pre', run)
    // Emphasize the opening phrase while preserving whitespace and the entire response.
    const [, space, lead] = text.match(/^(\s*)(how many\b|the total number of\b|\w+|\S)/)
    const mark = document.createElement('mark')
    mark.textContent = lead
    pre.replaceChildren(space, mark, text.slice(space.length + lead.length))
    $('.next-prob span', run).textContent = 'P(“' + target.trim() + '” next)'
    $('.next-prob b', run).textContent = pct(p, 2)
    run.style.setProperty('--prob', p*100 + '%')
  }

  function draw() {
    digits.hidden = behavior !== 2
    const unit = [199, 256, digit ? 20 : 60][behavior]
    const {prefix, target, control, runs} = examples[unit]
    const n = rates[rateIndex()], amplify = signIndex() === 1
    const key = (random ? 'random' : '') + (amplify ? '+' : '-')
    const name = (random ? 'Random ' : 'Unit ') + axis(random ? control : unit)
    $('#steer-prefix', box).textContent = prefix
    renderRun($('.baseline', box), 'Ordinary SGD', n + '×', target, runs[n].ordinary)
    renderRun($('.edited', box), name, (amplify ? '+' : '−') + n + '×', target, runs[n][key])
  }
  tabs($('#behaviors', box), 'Example', ['“How many”', 'Plus sign', 'Digits'], 0, i => { behavior = i; draw() })
  tabs(digits, 'Preferred digit', ['3', '5'], 0, i => { digit = i; draw() })
  tabs($('#unit-choice', box), 'Unit to adjust', ['Target unit', 'Random unit'], 0, i => { random = i === 1; draw() })
  draw()
}

async function trace() {
  const [samples, recipes, scan] = await Promise.all([load('examples'), load('recipes'), load('../data/scan-index.json')])
  const coords = new Map(scan.map(([key, pos, id]) => [id, [key, pos]]))
  const box = $('#trace .viz')
  box.innerHTML = '<div class="tools"><div class="choice"></div><button class="action">Reveal measurements</button></div>' +
    '<div class="legend"></div><div class="chart"></div><div class="trace-tokens"></div>' +
    '<div class="annotation" aria-live="polite"></div>' +
    '<details class="recipe"><summary>Where did this prediction come from?</summary>' +
    '<div class="subtle">The three largest terms for this position, by magnitude. Each term is the fitted weight times that reference’s deviation from the mean.</div>' +
    '<div class="calculation"></div></details>'
  let index = 0, active, revealed = false, version = 0
  const recipe = $('.recipe', box)
  async function breakdown() {
    const current = ++version
    if (!recipe.open) return
    const [probe, mean, terms, rest] = recipes[index][active]
    const snippets = await Promise.all(terms.map(async ([id, weight, effect]) => {
      const [key, pos] = coords.get(id)
      const {pieces} = await load('../data/contexts/'+key+'.json')
      const left = pieces.slice(0,pos).join('').slice(-14)
      const right = pieces.slice(pos+1).join('').slice(0,10)
      const term = weight * effect * 1000
      return '<tr><td><a href="./explorer.html#tokens/scan/' + id + '"><code>' +
        code(left,pieces[pos],right) + '</code></a></td><td>' + signed(weight,3) +
        '</td><td>' + signed(1000*effect,2) + '</td><td>' + signed(term,2) + '</td></tr>'
    }))
    if (version !== current) return
    $('.calculation', box).innerHTML = '<table><thead><tr><th>Reference token</th><th>Weight</th><th>Change − mean</th><th>Term</th></tr></thead><tbody>' +
      snippets.join('') + '<tr><td colspan="3">Remaining 997 terms</td><td>' + signed(rest*1000) +
      '</td></tr><tr><td colspan="3">Reference mean</td><td>' + signed(mean*1000) +
      '</td></tr><tr><th colspan="3">Prediction at probe ' + probe + '</th><th>' +
      signed(samples[index].trace[active][3]*1000) + '</th></tr></tbody></table>' +
      '<div class="small">Changes and terms in thousandths of a nat. We add before rounding. ' +
      '<a href="./article/recipes.json">Data</a></div>'
  }
  recipe.ontoggle = breakdown
  const chart = $('.chart', box), tokens = $('.trace-tokens', box), button = $('.action', box)
  function draw() {
    const {trace, scores} = samples[index]
    const predicted = trace.map(x => x[3]*1000)
    const actual = trace.map(x => x[2]*1000)
    const max = Math.max(...predicted.map(Math.abs), ...actual.map(Math.abs))
    const bound = Math.ceil(max / 5)*5
    const ticks = [-bound, -bound/2, 0, bound/2, bound]
    lines(chart, {title:'Predicted and measured changes at 60 held-out positions', ticks,
      labels:trace.map((_, i) => i === 0 || i === 59 || i%10 === 9 ? String(i+1) : ''),
      format:t => t, series:revealed ? [predicted, actual] : [predicted], cursor:active, dots:false,
      onPick:i => { active = i; draw() }})
    $('.legend', box).innerHTML = legend(revealed ? ['Prediction', 'Measurement'] : ['Prediction']) +
      '<span>Change in log-odds × 1,000</span>'
    ;[...tokens.children].forEach((btn,i) => btn.setAttribute('aria-pressed', active === i))
    $('.annotation', box).innerHTML = 'Token <code>' + span(trace[active][1]) + '</code> &nbsp; Predicted <b>' +
      signed(predicted[active]) + '</b>' + (revealed ? ' &nbsp; Measured <b>' + signed(actual[active]) +
      '</b><div class="subtle">Across all hidden positions · cosine ' + scores[0].toFixed(3) +
      ' · relative error ' + scores[1].toFixed(3) + '</div>' : '')
    button.textContent = revealed ? 'Hide measurements' : 'Reveal measurements'
    button.setAttribute('aria-pressed', revealed)
    breakdown()
  }
  function choose(i) {
    index = i
    const {trace} = samples[i]
    active = trace.reduce((best, row, j) => Math.abs(row[2]) > Math.abs(trace[best][2]) ? j : best, 0)
    tokens.replaceChildren(...trace.map((row, j) => {
      const b = document.createElement('button')
      b.textContent = row[1].replaceAll('\n','↵').replaceAll('\r','').replace(/^ +$/, '␣')
      b.setAttribute('aria-label', 'Position ' + (j+1) + ', token ' + b.textContent)
      b.onclick = () => { active = j; draw() }
      b.onkeydown = event => {
        const next = {ArrowLeft:-1, ArrowRight:1}[event.key]
        if (next && tokens.children[j+next]) {
          event.preventDefault()
          tokens.children[j+next].focus()
          tokens.children[j+next].click()
        }
      }
      return b
    }))
    draw()
  }
  for (const btn of $$('[data-gap]')) {
    btn.onclick = () => {
      if (index !== 0) $('#trace .choice button').click()
      active = samples[0].trace.findIndex(t => t[0] === Number(btn.dataset.gap))
      recipe.open = true
      revealed = true
      draw()
      recipe.scrollIntoView({block:'center'})
    }
  }
  button.onclick = () => { revealed = !revealed; draw() }
  tabs($('.choice', box), 'Source for the hidden trace', tokenNames, 0, choose)
  choose(0)
  watchSize(chart, draw)
}

const figures = Object.entries({
  opening, views:footprintView,
  'finding-predictable': async box => models(box, await load('comparison')),
  'finding-interpretable': cases,
  'finding-steerable': training,
  trace, walkthrough, film, fig1:comparisons, fig4:ranks, directions, fig5:repeatability,
  fig7:cases, fig8:reconstruction, fig9:training, fig10:specificity
}).map(([id,render]) => {
  const el = document.getElementById(id)
  return Promise.resolve().then(() => render($('.viz', el) || el)).catch(error => {
    console.error(id, error)
    const node = $('.viz', el) || el
    const msg = document.createElement('p')
    msg.textContent = 'This figure could not load. Please reload the article over HTTP.'
    node.append(msg)
  })
})

// A deep link can arrive before charts above the target have their final height.
const incoming = location.hash
if (/^#[a-z][a-z0-9-]*$/i.test(incoming)) {
  let navigated = false
  const dismiss = () => { navigated = true }
  const signals = ['wheel','touchstart','keydown','pointerdown']
  for (const name of signals) addEventListener(name, dismiss, {once:true,passive:true})
  Promise.all([...figures, document.fonts.ready]).then(() => requestAnimationFrame(() => {
    for (const name of signals) removeEventListener(name, dismiss)
    if (!navigated && location.hash === incoming) document.getElementById(incoming.slice(1))?.scrollIntoView()
  }))
}
