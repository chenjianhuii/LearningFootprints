import { $, esc, axis, pct, count, tabs, select, load, heatmap, legend, lines, watchSize,
         svg, tick, label, parts, keys, colors, domainNames, longDomains } from './shared.js'

const scoreNames = ['Median cosine', 'Relative error']
const detail = row => 'Median cosine <b>' + row[0].toFixed(3) + '</b> · pooled relative error <b>' + row[1].toFixed(3) + '</b>'
const shadeKey = low => '<div class="scale">' + (low ? 'Higher error' : 'Lower score') +
  '<i style="background:linear-gradient(90deg,#f0f4ec,#14554a)"></i>' +
  (low ? 'Lower error' : 'Higher score') + '</div>'
const matrixBase = '<div class="tools"><div class="part-pick"></div><div class="options"></div></div>' +
  '<div class="row"><div class="extra"></div><div class="scale-key"></div></div>' +
  '<div class="grid"></div><div class="annotation" aria-live="polite"></div>'

export function models(box, data) {
  const names = ['Qwen Math', 'OLMo 2', 'Gemma 2 IT', 'OLMo 3 Base']
  const sources = [...domainNames, 'All sources']
  const probeNames = ['All targets', 'Math', 'Code', 'Pretrain', 'Instruction']
  const probes = ['all', 'math', 'code', 'text', 'instruction']
  let part = 0, metric = 0, probe = 0, selected = [7, 0]
  box.innerHTML = matrixBase
  function draw() {
    const matrix = [...data.domains, 'all'].map(s => data.within[[keys[part], probes[probe], s].join('/')].slice(0, 4))
    $('.scale-key', box).innerHTML = shadeKey(metric)
    heatmap($('.grid', box), {
      title:parts[part] + ' prediction by source and model', rows:sources, columns:names,
      corner:'Source', selected, summary:true, format:x => x.toFixed(3),
      values:matrix.map(row => row.map(x => x[metric])), lowBetter:metric,
      domain:metric ? [0, 1.3] : [.4, 1],
      pick(i, j) {
        selected = [i, j]
        $('.annotation', box).innerHTML = '<b>' + names[j] + ' · ' + (longDomains[i] || 'All sources') +
          '</b><br>' + detail(matrix[i][j])
      }
    })
  }
  tabs($('.part-pick', box), 'Footprint component', parts, part, i => { part = i; draw() })
  tabs($('.options', box), 'Model comparison metric', scoreNames, metric, i => { metric = i; draw() })
  $('.extra', box).className += ' chooser'
  select($('.extra', box), 'Probe text', probeNames, probe, i => { probe = i; draw() })
  draw()
}

function budgets(box, data, extension) {
  let metric = 0, selected = [4,2]
  const labels = ['128', '512', '1k', '2k', '4k', '8k', '16k', '32.8k']
  box.innerHTML = matrixBase
  $('.part-pick', box).innerHTML = '<h4>How much can we recover?</h4>'
  $('.extra', box).innerHTML = '<span class="small">↓ References &nbsp; → Observed positions</span>'
  const grid = data.rows.map(n => data.columns.map(m => data.trials.filter(x => x[1] === n && x[2] === m)))
  const trials = a => a.map(x => x[3+metric]).sort((a,b) => a-b)
  function draw() {
    $('.scale-key', box).innerHTML = shadeKey(metric)
    heatmap($('.grid', box), {
      title:scoreNames[metric] + ' by reference and observation budget',
      rows:data.rows, columns:labels, corner:'', selected, style:'dense sweep',
      format:v => v.toFixed(2), values:grid.map(r => r.map(cell => trials(cell)[1])),
      domain:metric ? [.2, 1.15] : [.25, .95], lowBetter:metric,
      pick(i, j) {
        selected = [i,j]
        const [lo,mid,hi] = trials(grid[i][j])
        $('.annotation', box).innerHTML = count(data.rows[i]) + ' references × ' + count(data.columns[j]) +
          ' observed positions<br>' + scoreNames[metric] + ' <b>' + mid.toFixed(3) + '</b> · range ' +
          lo.toFixed(3) + '–' + hi.toFixed(3)
      }
    })
  }
  tabs($('.options', box), 'Budget metric', scoreNames, metric, i => { metric = i; draw() })
  draw()
  const extra = $('#expansion')
  extra.innerHTML = '<div class="tools"><div></div></div><table><thead><tr><th>Hidden positions</th>' +
    '<th>Cosine</th><th>Relative error</th></tr></thead><tbody></tbody></table>'
  function fill(i) {
    $('tbody', extra).innerHTML = extension[keys[i]].map(([n,c,e]) =>
      '<tr><td>' + count(n) + '</td><td>' + c.toFixed(4) + '</td><td>' + e.toFixed(4) + '</td></tr>').join('')
  }
  tabs($('.tools div', extra), 'Target expansion component', parts, 0, fill)
  fill(0)
}

function stages(box, data) {
  let part = 0, step = 3, metric = 0
  const steps = ['Base', '1k', '30k', '45k']
  box.innerHTML = '<div class="tools"><div class="part-pick"></div><div class="measure chooser"></div></div>' +
    '<div class="legend"></div><div class="chart"></div>' +
    '<div class="track"><label for="which-stage">Checkpoint</label><input id="which-stage" type="range" min="0" max="3" value="3"><output></output></div>' +
    '<div class="annotation" aria-live="polite"></div>'
  const chart = $('.chart', box), range = $('input', box)
  function draw() {
    const key = keys[part]
    const fresh = data.within[key+'/all/all'].slice(3).map(row => row[metric])
    const frozen = [fresh[0],...data.transfer[key].map(row => row[metric])]
    const values = [fresh, frozen]
    const top = metric ? Math.ceil(2*Math.max(...values.flat()))/2 : 1
    $('.legend', box).innerHTML = legend(['Refit at checkpoint', 'Frozen at base'])
    lines(chart, {title:'OLMo 3 training trajectory, ' + scoreNames[metric], labels:steps, series:values,
      ticks:[0,.25,.5,.75,1].map(x => x*top), format:v => Number(v.toFixed(2)), cursor:step,
      onPick:i => { step=i; draw() }})
    range.value = step
    $('output', box).textContent = steps[step]
    $('.annotation', box).innerHTML = scoreNames[metric] + ' · Refit <b>' + fresh[step].toFixed(3) +
      '</b> · Frozen <b>' + frozen[step].toFixed(3) +
      '</b><div class="subtle">Overlap with the base model’s top 32 directions · ' +
      pct(data.overlap[key+'/32'][step]) + ' (mean squared cosine of principal angles across all 10,474 spans)</div>'
  }
  range.oninput = () => { step = range.valueAsNumber; draw() }
  tabs($('.part-pick', box), 'Training stage component', parts, 0, i => { part = i; draw() })
  select($('.measure', box), 'Metric', scoreNames, 0, i => { metric = i; draw() })
  draw()
  watchSize(chart, draw)
}

export async function comparisons(box) {
  const [data, sweep] = await Promise.all([load('comparison'), load('budgets')])
  models(box, data)
  budgets($('#fig2 .viz'), sweep, data.expansion)
  stages($('#fig3 .viz'), data)
}

export async function ranks(box) {
  const {cover} = await load('comparison')
  const values = cover['rep/natural_measured/pca']
  const ranks = [8,16,32,64,128,256]
  let rank = 3
  box.innerHTML = '<div class="rank-summary" aria-live="polite"></div><div class="chart"></div>' +
    '<div class="track"><label for="rank">Rank</label><input id="rank" type="range" min="0" max="5" value="3"><output></output></div>'
  const chart = $('.chart', box), slider = $('input', box)
  function draw() {
    const value = values[rank]
    $('.rank-summary', box).innerHTML = '<strong>' + pct(value,2) + '</strong> <span>of held-out variance captured<br>' +
      '<span class="small">PCA · Representation · Fixed-rate SGD</span></span>'
    lines(chart, {title:'Representation variance captured by PCA', labels:ranks, series:[values],
      ticks:[.85,.88,.91,.94,.97,1], format:x => pct(x,0), color:[colors[2]], cursor:rank,
      onPick:i => { rank=i; draw() }})
    slider.value = rank
    slider.setAttribute('aria-valuetext', ranks[rank] + ' directions')
    $('output', box).textContent = ranks[rank] + ' axes'
  }
  slider.oninput = () => { rank = slider.valueAsNumber; draw() }
  draw()
  watchSize(chart, draw)
}

export async function directions(box) {
  const data = await load('directions')
  const {ranks, thresholds} = data
  const methods = ['pca', 'ica', 'varimax']
  const labels = ['PCA', 'ICA', 'Varimax']
  const palette = [colors[1], colors[0], colors[2]]
  let rank = ranks.length - 1, cutoff = thresholds.indexOf(.95)
  const plot = (id, name) => '<div class="' + id + '"><h4>' + name + '</h4>' +
    '<div class="legend" aria-live="polite"></div><div class="chart"></div></div>'
  const control = (id, name, n) => '<div class="track"><label for="' + id + '">' + name + '</label>' +
    '<input type="range" id="' + id + '" min="0" max="' + (n-1) + '"><output for="' + id + '"></output></div>'
  box.innerHTML = control('match-rank','Rank',ranks.length) +
    '<div class="match-grid">' + plot('counts','Repeatable directions') +
    plot('coverage','Held-out variance captured') + '</div>' +
    '<div class="subtle">Both plots use the original cosine cutoff of 0.70.</div>' +
    '<div class="sensitivity">' + plot('sweep','Repeatable directions at stricter cutoffs') +
    control('match-cutoff','Minimum cosine',thresholds.length) + '</div>'

  function position(id, index, text) {
    const field = $('#' + id, box)
    field.value = index
    field.setAttribute('aria-valuetext', text)
    $('output', field.parentElement).textContent = text
  }
  function drawPlot(selector, series, options, format = String) {
    const node = $(selector, box)
    const scores = labels.map((name, i) => name + ' <b>' + format(series[i][options.cursor]) + '</b>')
    $('.legend', node).innerHTML = legend(scores, palette)
    lines($('.chart', node), {series, color:palette, format:String, ...options})
  }
  function sensitivity() {
    const series = methods.map(m => data.sweep[m][rank])
    const peak = Math.max(...series.map(row => row[0]))
    const step = [2, 4, 8, 12, 25, 50, 65].find(n => 4*n >= peak)
    const name = 'Repeatable directions at rank ' + ranks[rank]
    $('.sweep h4', box).textContent = name + ' by cosine cutoff'
    drawPlot('.sweep', series, {
      title:name + ' as the minimum matched cosine increases',
      labels:thresholds.map((c,i) => i % 5 ? '' : c.toFixed(2)),
      ticks:[0,step,2*step,3*step,4*step], cursor:cutoff, height:190,
      onPick:i => { cutoff=i; sensitivity() }
    })
    position('match-cutoff',cutoff,thresholds[cutoff].toFixed(2))
  }
  function draw() {
    const common = {labels:ranks, cursor:rank, height:240, onPick:i => { rank=i; draw() }}
    drawPlot('.counts', methods.map(m => data[m]), {
      ...common, title:'Number of repeatable directions by rank', ticks:[0,50,100,150,200]
    })
    drawPlot('.coverage', methods.map(m => data.coverage[m]), {
      ...common, title:'Held-out variance captured by repeatable directions with refitted coefficients',
      ticks:[.6,.7,.8,.9,1], format:x => pct(x,0)
    }, x => pct(x,2))
    position('match-rank',rank,String(ranks[rank]))
    sensitivity()
  }
  $('#match-rank', box).oninput = e => { rank=e.target.valueAsNumber; draw() }
  $('#match-cutoff', box).oninput = e => { cutoff=e.target.valueAsNumber; sensitivity() }
  draw()
  watchSize($('.counts .chart', box), draw)
}

export async function repeatability(box) {
  const [{points, cover}, names] = await Promise.all([load('stability'),load('../data/interpretations.json')])
  let selected = 4, screen = 1
  box.innerHTML = '<div class="tools"><div class="filter"></div><label>Unit <input type="number" min="1" max="256" value="4"></label></div>' +
    '<div class="scatter"><div class="chart"></div><div class="unit-detail" aria-live="polite"></div></div>' +
    '<div class="legend"></div><div class="annotation"></div>'
  const chart = $('.chart', box), which = $('input', box)
  function draw() {
    const w = Math.max(220,chart.clientWidth), h = Math.min(380, w*.78 + 80)
    const x = value => 46 + value * (w-64)
    const y = value => 18 + (1-value) / 2 * (h-72)
    let marks = ''
    for (const t of [0,.25,.5,.75,1]) marks += tick(x(t), y(-1), x(t), y(1)) + label(x(t),h-33,t)
    for (const t of [-1,-.5,0,.5,1]) marks += tick(x(0),y(t),x(1),y(t),t===0) + label(37,y(t)+4,t,'end')
    marks += label(x(.5),h-6,'Minimum matched cosine') +
      '<g transform="translate(10 ' + y(0) + ') rotate(-90)">' + label(0,0,'Coefficient correlation') + '</g>'
    if (screen) {
      marks += '<rect x="' + x(.7) + '" y="' + y(1) + '" width="' + (x(1)-x(.7)) + '" height="' +
        (y(.6)-y(1)) + '" fill="#edf4e9" stroke="#6a917c" stroke-dasharray="4,3"/>'
    }
    const point = points[selected-1]
    for (const p of points) {
      const fill = !screen || p[screen+5] ? '#1e7061' : '#aaa99c'
      const cx = x(p[1]), cy = y(p[2])
      marks += p[3] ? '<circle fill="'+fill+'" fill-opacity=".73" r="3.6" cx="'+cx+'" cy="'+cy+'"/>' :
        '<path d="M'+(cx-2.5)+' '+(cy-2.5)+'l5 5m-5 0l5 -5" stroke="'+fill+'" stroke-width="1.5"/>'
    }
    marks += '<circle cx="'+x(point[1])+'" cy="'+y(point[2])+'" r="6.5" stroke="white" stroke-width="2" fill="#b04a1e"/>'
    chart.innerHTML = svg(w, h, 'Split-half repeatability of all 256 units. Choose a number to inspect individual measurements.', marks)
    chart.style.cursor = 'crosshair'
    chart.onclick = event => {
      const rect = chart.getBoundingClientRect()
      const dist = p => Math.hypot(x(p[1])-event.clientX+rect.left, y(p[2])-event.clientY+rect.top)
      const nearest = points.reduce((a,b) => dist(a)<dist(b) ? a : b)
      if (dist(nearest)<24) { selected=nearest[0]; draw() }
    }
    which.value = selected
    const id = axis(selected)
    $('.unit-detail', box).innerHTML = '<a href="./explorer.html#axes/' + id + '">Unit ' + id +
      ' ↗</a><h4>' + esc(names[id].title) + '</h4><dl>' +
      ['Min. cosine','Correlation','Consistent match','Predictor correlation','Sign agreement'].map((key,i) =>
        '<dt>' + key + '</dt><dd>' + (i === 2 ? (point[3] ? 'Yes' : 'No') : i === 4 ? pct(point[5]) : point[i+1].toFixed(3)) +
        '</dd>').join('') + '</dl><b>' + (!screen || point[screen+5] ? 'Included' : 'Outside this selection') + '</b>'
    $('.legend', box).innerHTML = '<span style="color:#1e7061">● Selected set</span> <span>× Inconsistent match</span> <span style="color:#a8431a">● Unit ' + id + '</span>'
    $('.annotation', box).innerHTML = '<b>' + cover[screen][0] + ' units</b> with refitted coefficients capture <b>' + pct(cover[screen][1],2) +
      '</b> of the held-out variance. ' + ['All directions included.', 'Requires matching assignments, cosine ≥ 0.70 and correlation ≥ 0.60.',
      'Also requires predictor correlation ≥ 0.60 and sign agreement ≥ 65%.'][screen]
  }
  which.onchange = () => { selected = Math.max(1, Math.min(256, Math.round(which.valueAsNumber||4))); draw() }
  tabs($('.filter', box), 'Axis selection', ['All','Repeatable','Repeatable + predictable'], screen, i => { screen = i; draw() })
  draw()
  watchSize(chart, draw)
}

export async function reconstruction(box) {
  const [{scores}, {domains}] = await Promise.all([load('reconstruction'), load('comparison')])
  const banks = [...domains, 'mixed']
  const names = [...longDomains, 'Mixed']
  const rows = [...domainNames,'Mixed']
  rows[4] = 'Instr.'
  const columns = ['GSM<br>sample', 'GSM<br>ref.', 'Hard<br>sample', 'Hard<br>ref.', 'Instr.', 'Pre<wbr>train', 'Code']
  let component = 0, target = 0, selected = [1, 1]
  const targets = ['Finite SGD target','First-order target']
  box.innerHTML = matrixBase
  $('.scale-key', box).innerHTML = shadeKey(false)
  const mean = values => values.reduce((sum, value) => sum+value, 0) / values.length
  function draw() {
    const output = keys[component]
    const mode = target ? 'natural_jvp' : 'actual_sgd_measured'
    const matrix = fit => banks.map(bank => domains.map(domain =>
      scores[[fit, output, mode, bank, domain].join('/')]))
    const tables = [matrix('total'), matrix('rep')]
    const cells = tables[component]
    const values = cells.map(row => row.map(x => x[0]))
    const count = cells[0].reduce((n, cell) => n+cell[1], 0)
    const means = tables.map(table => mean(table.flat().map(cell => cell[0])))
    $('.extra', box).innerHTML = '<span class="small">Test domain → &nbsp; ' + count + ' positions</span>'
    heatmap($('.grid', box), {
      title:parts[component] + ' reconstruction · ' + targets[target], rows, columns,
      corner:'Fit on ↓', style:'dense', selected, summary:true, values, format:x => pct(x,0), domain:[.3,1],
      pick(i, j) {
        selected = [i,j]
        const [value,n,lo,hi] = cells[i][j]
        const paired = scores[[output,output,'matched_jvp',banks[i],domains[j]].join('/')]
        const finite = scores[[output,output,'actual_sgd_measured',banks[i],domains[j]].join('/')]
        $('.annotation', box).innerHTML = '<b>' + names[i] + ' → ' + names[j] + ' &nbsp; ' + pct(value,2) + '</b>' +
          ' · ' + n + ' test positions · 95% interval ' + pct(lo,2) + '–' + pct(hi,2) +
          '<div class="subtle">On the same ' + paired[1] + ' positions &nbsp; · &nbsp; First-order ' +
          pct(paired[0],2) + ' &nbsp; · &nbsp; Finite SGD ' + pct(finite[0],2) + '</div>' +
          '<div class="same-target"><strong>Both fits scored on ' +
          (component ? 'representation changes' : 'the full footprint') + '</strong>' +
          '<table><thead><tr><th>Fit</th><th>This cell</th><th>Row mean</th><th>All 56 cells</th></tr></thead><tbody>' +
          tables.map((table,k) => '<tr><th scope="row">' + parts[k] + '</th><td>' + pct(table[i][j][0],2) +
          '</td><td>' + pct(mean(table[i].map(c => c[0])),2) + '</td><td>' + pct(means[k],2) +
          '</td></tr>').join('') + '</tbody></table></div>'
      }
    })
  }
  select($('.part-pick', box), 'Footprint', parts.slice(0,2), component, i => { component=i; draw() })
  select($('.options', box), 'Scoring target', targets, target, i => { target=i; draw() })
  draw()
}
