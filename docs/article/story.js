import { rotation, retention, walkthrough } from "./geometry.js"
import { $, $$, esc, signed, span, pct, tabs, load, select, lines, legend, watchSize, reduceMotion } from './shared.js'
import { comparisons, ranks, repeatability, reconstruction } from './results.js'
import { domains, cases, mixer } from './units.js'
import { training, specificity } from './training.js'

const menu = $('#contents')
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
    sections.filter(([, section]) => section.getBoundingClientRect().top < innerHeight * .34).at(-1)
  sections.forEach(([link]) => {
    if (current?.[0] === link) link.setAttribute('aria-current', 'location')
    else link.removeAttribute('aria-current')
  })
}
addEventListener('scroll', reading, {passive:true})
new ResizeObserver(reading).observe(document.body)
reading()

const tokenNames = ['Space', 'Digit', '#']
const probability = logOdds => 1 / (1 + Math.exp(-logOdds))
const code = (left, mid, right) => esc(left) + '<mark>' + span(mid) + '</mark>' + esc(right)

// Draw smoothed contours through order statistics of successive probe blocks.
// Use a power scale and stagger contours slightly, so small changes remain visible.
function landscape(canvas, values) {
  const context = canvas.getContext('2d')
  const rows = 34, cols = 50
  const paths = []
  for (let j=0; j<cols; j++) {
    const range = values.slice(Math.floor(j*values.length/cols), Math.floor((j+1)*values.length/cols))
    paths.push(range.sort((a,b) => a-b))
  }
  return progress => {
    const w = canvas.clientWidth, h = canvas.clientHeight
    const scale = Math.max(1, Math.min(devicePixelRatio, 2))
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
      canvas.width = Math.round(w * scale)
      canvas.height = Math.round(h * scale)
    }
    context.setTransform(scale, 0, 0, scale, 0, 0)
    context.clearRect(0, 0, w, h)
    for (const sign of [1,-1]) {
      const ink = sign === 1 ? '196,75,15' : '25,100,150'
      for (let r=0;r<rows;r++) {
        const t = r/(rows-1)
        const pts = []
        for (let j=0; j<cols; j++) {
          const x = j/(cols-1), a = paths[j]
          const i = Math.floor(t**2 * 170)
          const mag = Math.max(0, sign * (sign === 1 ? a.at(-1-i) : a[i])) / 32000
          const y = mag**.42
          const reveal = Math.min(1, Math.max(0, 2*progress - x))
          const height = y * (1 - (1 - reveal)**3)
          pts.push([w*(.145+.62*x+.085*t), h*(.5 - sign*.44*height)])
        }
        context.beginPath()
        context.moveTo(w*.01,h*.5)
        context.bezierCurveTo(w*.08,h*.5,w*.077,pts[0][1], ...pts[0])
        for (let j = 1; j < cols; j++) {
          const [x,y] = pts[j], [a,b] = pts[j-1]
          context.quadraticCurveTo(a,b,(a+x)/2,(b+y)/2)
        }
        context.bezierCurveTo(pts.at(-1)[0]+w*.08,pts.at(-1)[1],w*.915,h*(.5 - sign*.215),w*.99,h*(.5 - sign*.215))
        context.strokeStyle = 'rgba(' + ink + ',.62)'
        context.lineWidth = w<440 ? .55 : 1
        context.stroke()
        if (progress > 0 && progress < 1 && r % 5 === 0) {
          const [x,y] = pts[Math.floor(progress*(cols-1))]
          context.beginPath()
          context.fillStyle = 'rgb(' + ink + ')'
          context.arc(x,y,2.25,0,2*Math.PI)
          context.fill()
        }
      }
      context.beginPath()
      context.arc(w*.99,h*(.5-sign*.215),3,0,2*Math.PI)
      context.fillStyle='rgb('+ink+')'
      context.fill()
    }
  }
}
async function opening() {
  const samples = await load('examples')
  let selected = 0, request = 0, draw, metric = 0
  const canvas = $('#landscape')
  let frame
  function play() {
    cancelAnimationFrame(frame)
    if (!draw) return
    const start = performance.now()
    function tick(time) {
      const progress = reduceMotion.matches ? 1 : Math.min(1, Math.max(0, time-start) / 1300)
      draw(progress)
      if (progress < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
  }
  async function show(i, animate = true) {
    if (animate) selected = i
    const version = animate ? ++request : request
    const {source, probes} = samples[i]
    const row = await load(String(source[0]))
    if (version !== request) return
    const excerpts = [
      [['… j + k &=', '2 + (-3)'], ['3 1/4 =', '3 + 1/4'], ['3 + 1/4 =', '12 + 1)']],
      [['…5*2=10>>', '0 hours'], ['10+5=', '5'], ['… (12 +', '1)/4']],
      [['', ' (x - 4)^2 + …'], ['', ' Total after…'], ['', '3_mushrooms…']]
    ][i]
    $('#sample').innerHTML = code(excerpts[0][0], source[2], excerpts[0][1])
    $$('#extremes > div').forEach((node, j) => {
      const [, , token, , base, delta] = probes[j * 4]
      $('code', node).innerHTML = code(excerpts[j+1][0], token, excerpts[j+1][1])
      const precision = i === 2 ? 3 : 2
      $('b', node).textContent = metric ?
        signed(base, 4) + ' → ' + signed(base+delta, 4) :
        pct(probability(base), precision) + ' → ' + pct(probability(base+delta), precision)
    })
    if (animate) {
      draw = landscape(canvas, row.effects)
      play()
    }
  }
  tabs($('#choose-token'), 'Training token', tokenNames, selected, show)
  tabs($('#score-units'), 'Prediction scores', ['Probability', 'Log-odds'], 0, i => {
    metric = i
    show(selected, false)
  })
  $('#replay').onclick = play
  watchSize(canvas, () => draw?.(1))
  await show(0)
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

async function splitDemo() {
  const {probes} = (await load('examples'))[0]
  const box = $('#split-demo')
  box.innerHTML = '<div class="row"><strong>One probe, three scores</strong><div></div></div>' +
                  '<div class="stages"></div><div class="subtle"></div>'
  function draw(i) {
    const [, , , , base, delta, feature, head] = probes[i*4]
    $('.stages', box).innerHTML = [base, base+head, base+delta].map((v, j) =>
      '<div><span>' + ['Old model','New readout','New model'][j] + '</span><b>' + v.toFixed(5) + '</b></div>').join('→')
    $('.subtle', box).textContent = 'Change in log-odds · Readout ' + signed(head, 5) +
      ' and representation ' + signed(feature, 5) + ' give a total of ' + signed(delta, 5) + '.'
  }
  select($('.row div', box), 'Probe', ['␣ before 3', '␣( before 12'], 0, draw)
  draw(0)
}

const figures = Object.entries({
  opening, trace, rotation, retention, walkthrough, 'split-demo':splitDemo, fig1:comparisons, fig4:ranks, fig5:repeatability,
  fig6:domains, fig7:cases, mix:mixer, fig8:reconstruction, fig9:training, fig10:specificity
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
