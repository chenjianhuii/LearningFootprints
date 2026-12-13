import { $, axis, pct, esc, signed, legend, span, direction, load, tabs, select, lines,
         watchSize, biBar, colors } from './shared.js'

export const arms = ['amplify','normal','ablate','random']
export const armNames = ['Amplify','Ordinary','Subtract','Random']
export const palette = [colors[0], '#273b34', colors[1], '#978d79']
const rates = [1, 10, 30, 100]
const labels = {
  '004_numeric_all':'All numeric',
  '004_numeric_math':'Equations',
  '004_numeric_python':'Python numbers',
  '004_numeric_prose':'Numeric prose',
  '004_nonnumeric_prose':'Other prose',
  '006_math_python':'Math comments',
  '006_python':'Python comments',
  '006_hashtag':'Hashtags',
  '006_markdown':'Markdown',
  '006_final_answer':'Final answers',
}
const groups = unit => Object.keys(labels).filter(k => k.startsWith(axis(unit)))
const get = (data, unit, rate, group, arm, metric = 'tracks') => data[metric][[unit, rate, group, arm].join('/')]
const rateLabel = n => n + '×'
const unitList = ['Unit 004', 'Unit 006']

export async function training(box) {
  const data = await load('training')
  let unit = 4, rate = 1, group = groups(unit)[0], step = 20, player = null, view = 0
  box.innerHTML = '<div class="tools"><div class="units"></div><div class="samples chooser"></div>' +
    '<div class="rates chooser"></div></div><div class="row"><div class="mode"></div>' +
    '<div class="small">Thousandths of a nat</div></div><div class="legend"></div><div class="chart"></div>' +
    '<div class="track"><button class="action">Play</button><input aria-label="Training step" type="range" min="0" max="20" value="20">' +
    '<output>Step 20</output></div><div class="annotation"></div>'
  const chart = $('.chart', box), slider = $('input', box), btn = $('.action', box)
  function draw() {
    const raw = arms.map(arm => get(data,unit,rate,group,arm))
    const series = raw.map(row => row.map((v, j) => 1000*(v-(view ? raw[1][j] : 0))))
    const min = Math.min(...series.flat()), max = Math.max(...series.flat())
    const magnitude = 10 ** Math.floor(Math.log10((max-min)/4))
    const increment = [1,2,2.5,5,10].map(v => v*magnitude).find(v => v >= (max-min)/4)
    const lo = Math.floor(min/increment), hi = Math.ceil(max/increment)
    const ticks = Array.from({length:hi-lo+1},(_,i) => (lo+i)*increment)
    slider.value = step
    $('output', box).textContent = 'Step ' + step
    $('.legend', box).innerHTML = legend(armNames.map((name,i) => name + ' <b>' +
      signed(series[i][step],rate < 10 ? 3 : 2) + '</b>'),palette)
    lines(chart, {title:'Stepwise change for ' + labels[group], labels:raw[0].map((_,i) => i%5 ? '' : i),
      series, ticks, color:palette, end:step, cursor:step, dots:false, height:295,
      format:n => Number(n.toFixed(4)), onPick:i => { stop(); step=i; draw() }})
    const d = 1000*(raw[0][step]-raw[1][step])
    const p = unit === 4 && step === 20 ?
      '<div class="subtle">Mean space probability · Ordinary ' + pct(get(data,unit,rate,group,'normal','probability'),3) +
      ' · Amplify ' + pct(get(data,unit,rate,group,'amplify','probability'),3) + '</div>' : ''
    $('.annotation', box).innerHTML = 'Amplify vs ordinary at step ' + step + ' &nbsp; <b>' + signed(d,3) +
      '</b> · ' + (group.endsWith('_all') ? 48 : 16) + ' prefixes' + p
  }
  function stop() {
    clearInterval(player)
    player = null
    btn.textContent = step === 20 ? 'Replay' : 'Play'
  }
  function choices() {
    const sample = $('.samples', box)
    sample.replaceChildren()
    select(sample, 'Test', groups(unit).map(k => labels[k]), 0, i => { group=groups(unit)[i]; draw() })
    $('.rates', box).hidden = unit !== 4
  }
  btn.onclick = () => {
    if (player) return stop()
    if (step === 20) step = 0
    draw()
    btn.textContent = 'Pause'
    player = setInterval(() => {
      step++
      draw()
      if (step === 20) stop()
    }, 240)
  }
  slider.oninput = () => { step = slider.valueAsNumber; stop(); draw() }
  const lr = select($('.rates', box), 'Learning rate', rates.map(rateLabel), 0, i => { rate=rates[i]; draw() })
  tabs($('.units', box), 'Training intervention', unitList, 0, i => {
    unit=i ? 6 : 4
    rate=1
    lr.selectedIndex = 0
    group=groups(unit)[0]
    choices()
    draw()
  })
  tabs($('.mode', box), 'Reference score', ['From step 0','Vs ordinary SGD'], 0, i => { view=i; draw() })
  choices()
  draw()
  watchSize(chart,draw)
}

export async function specificity(box) {
  const data = await load('training')
  let unit = 4, rate = 1, arm = 'amplify', active = '004_numeric_prose'
  box.innerHTML = '<div class="tools"><div class="units"></div><div class="arms"></div><div class="rates chooser"></div></div>' +
    '<div class="subtle">Difference from ordinary SGD · thousandths of a nat</div>' +
    '<div class="score-bars"></div><div class="example-prefix"></div>'
  function show() {
    const [prefix, token, alt] = data.prefixes[active]
    $('.example-prefix', box).innerHTML = '<div class="small">' + labels[active] +
      ' · one of 16 test prompts · ' + span(token) + ' vs ' + (alt ? span(alt) : 'the rest of the vocabulary') +
      '</div><code class="snip">' + esc(prefix) + '<mark>' + span(token) + '</mark></code>'
  }
  function draw() {
    const tests = groups(unit).filter(k => !k.endsWith('_all'))
    const delta = (k,a) => 1000*(get(data,unit,rate,k,a)[20]-get(data,unit,rate,k,'normal')[20])
    const max = Math.max(...tests.flatMap(k => arms.map(a => Math.abs(delta(k,a)))))
    const container = $('.score-bars', box)
    container.innerHTML = tests.map(k => {
      const value = delta(k,arm)
      return '<button data-group="' + k + '" aria-pressed="' + (active === k) + '">' + labels[k] +
        '</button>' + biBar(value, max) + '<span class="num ' + direction(value) + '">' + signed(value,3) + '</span>'
    }).join('')
    for (const btn of container.querySelectorAll('button')) btn.onclick = () => {
      active = btn.dataset.group
      for (const b of container.querySelectorAll('button')) b.setAttribute('aria-pressed', b===btn)
      show()
    }
    $('.rates', box).hidden = unit !== 4
    show()
  }
  const lr = select($('.rates', box), 'Learning rate', rates.map(rateLabel), 0, i => { rate = rates[i]; draw() })
  tabs($('.units', box), 'Specificity experiment', unitList, 0, i => {
    unit = i ? 6 : 4
    rate = 1
    lr.selectedIndex = 0
    active = i ? '006_hashtag' : '004_numeric_prose'
    draw()
  })
  tabs($('.arms', box), 'Training branch', ['Amplify','Subtract','Random'], 0, i => {
    arm = ['amplify','ablate','random'][i]
    draw()
  })
  draw()
}
