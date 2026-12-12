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

function models(box, data) {
  const names = ['Qwen Math', 'OLMo 2', 'Gemma 2 IT', 'OLMo 3 Base']
  const sources = [...domainNames, 'All sources']
  const probeNames = ['All targets', 'Math', 'Code', 'Text', 'Instruction']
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
  const ranks = [8,16,32,64,128,256]
  let part = 1, protocol = 0, rank = 3
  box.innerHTML = '<div class="tools"><div class="part-pick"></div><div class="protocol"></div></div>' +
    '<div class="rank-summary"></div><div class="chart"></div>' +
    '<div class="track"><label for="rank">Rank</label><input id="rank" type="range" min="0" max="5" value="3"><output></output></div>' +
    '<div class="annotation" aria-live="polite"></div>'
  const chart = $('.chart', box), slider = $('input', box)
  function draw() {
    const name = keys[part] + (protocol ? '/equal/' : '/natural_measured/')
    const values = cover[name+'pca'], ica = cover[name+'ica']
    const value = values[rank]
    $('.rank-summary', box).innerHTML = '<strong>' + pct(value) + '</strong> <span>of variation captured<br>' +
      '<span class="small">' + pct(1-value) + ' left outside the span</span></span>'
    lines(chart, {title:parts[part] + ' variance covered by rank', labels:ranks, series:[values],
      ticks:[.5,.6,.7,.8,.9,1], format:x => pct(x,0), color:[colors[2]], cursor:rank,
      onPick:i => { rank=i; draw() }})
    slider.value = rank
    $('output', box).textContent = ranks[rank] + ' axes'
    $('.annotation', box).innerHTML = 'PCA <b>' + pct(value,2) + '</b>' + (rank < 4 ?
      ' · ICA <b>' + pct(ica[rank],2) + '</b> · Varimax <b>' + pct(cover[name+'varimax'][rank],2) +
      '</b><div class="subtle">All three span the same space at this rank. The choice of axes changes what a single coordinate means.</div>' :
      '<div class="subtle">The rotation comparison runs through rank 64. At ranks 128 and 256 this sweep measured PCA only.</div>')
  }
  slider.oninput = () => { rank = slider.valueAsNumber; draw() }
  tabs($('.part-pick', box), 'Rank component', parts, part, i => { part = i; draw() })
  tabs($('.protocol', box), 'Update size', ['Fixed-rate SGD', 'Equal length'], 0, i => { protocol = i; draw() })
  draw()
  watchSize(chart, draw)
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
  const [data, compare] = await Promise.all([load('reconstruction'),load('comparison')])
  let truth = 0, selected = [7, 6]
  const col = ['GSM<br>sample', 'GSM<br>ref.', 'Hard<br>sample', 'Hard<br>ref.', 'Instr.', 'Text', 'Code']
  const sources = [...compare.domains, 'mixed']
  const full = [...longDomains, 'Mixed']
  box.innerHTML = matrixBase
  $('.part-pick', box).innerHTML = '<h4>Test the dictionary</h4>'
  $('.extra', box).innerHTML = '<span class="small">↓ Fit on &nbsp; → Reconstruct updates from</span>'
  $('.scale-key', box).innerHTML = shadeKey(false)
  function draw() {
    const mode = truth ? 'actual_sgd_measured' : 'natural_jvp'
    const cells = sources.map(bank => compare.domains.map(target => data[[mode,bank,target].join('/')]))
    const values = cells.map(row => row.map(x => x[0]))
    heatmap($('.grid', box), {
      title:'Held-out representation reconstruction', rows:[...domainNames,'Mixed'], columns:col,
      corner:'Fit on', style:'dense', selected, summary:true, values, format:x => pct(x,0), domain:[.3,1],
      pick(i, j) {
        selected = [i,j]
        const [value,n,lo,hi] = cells[i][j]
        const macro = values[i].reduce((s,x) => s+x,0) / 7
        $('.annotation', box).innerHTML = '<b>' + full[i] + ' → ' + full[j] + ' &nbsp; ' + pct(value,2) + '</b>' +
          ' · ' + n + ' test positions · 95% problem bootstrap interval ' + pct(lo) + '–' + pct(hi) +
          '<div class="subtle">Mean across the seven columns for this dictionary · ' + pct(macro,2) + '</div>'
      }
    })
  }
  tabs($('.options', box), 'Response used for scoring', ['First-order target','Finite SGD target'], truth,
       i => { truth = i; draw() })
  draw()
}
