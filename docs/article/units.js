import { $, axis, esc, load, pct, signed, direction, tabs, select, longDomains, domainNames, snippet, biBar } from './shared.js'

const names = () => load('../data/interpretations.json')
const number = v => Math.abs(v) < .0001 ? v.toExponential(2) : v.toPrecision(3)
const link = id => './explorer.html#axes/' + axis(id)

export async function domains(box) {
  const [{rms, median}, notes] = await Promise.all([load('scan'), names()])
  let unit = 4, mode = 0, statistic = 0
  box.innerHTML = '<div class="tools"><div class="chooser"></div><div class="mode"></div></div>' +
    '<div class="summary-metric"></div><div class="bar-grid"></div><div class="annotation" aria-live="polite"></div>'
  const picker = select($('.chooser', box), 'Unit', Object.entries(notes).sort(([a],[b]) => +a - +b)
    .map(([id, note]) => id + ' · ' + note.title), unit - 1, i => { unit = i+1; draw() })
  picker.style.width = 'min(60vw, 260px)'
  function draw() {
    const measure = statistic ? median : rms
    const kind = statistic ? 'median' : 'RMS'
    const data = [measure[mode], measure[2]].map(arr => arr.map(row => row[unit-1]))
    const grid = $('.bar-grid', box)
    const headers = ['Position domain', 'Activation '+kind, 'Decoder '+kind]
    grid.innerHTML = headers.map(t => '<b>' + t + '</b>').join('') + domainNames.map((name, i) =>
      '<div>' + name + '</div>' + data.map((col,j) =>
        '<div class="read"><div class="bar"><i style="background:' + (j ? '#38799c' : '#c66535') +
        ';width:' + pct(col[i] / Math.max(...col)) + '"></i></div><span class="num">' + number(col[i]) +
        '</span></div>').join('')).join('')
    const top = data.map(col => longDomains[col.indexOf(Math.max(...col))])
    $('.annotation', box).innerHTML = '<a href="' + link(unit) + '">Unit ' + axis(unit) + ' · ' + esc(notes[axis(unit)].title) + ' ↗</a><br>Largest activation ' + kind + ' · ' +
      top[0] + '<br>Largest decoder response ' + kind + ' · ' + top[1]
  }
  tabs($('.summary-metric',box),'Summary statistic',['RMS','Median magnitude'],0,i => { statistic=i; draw() })
  tabs($('.mode', box), 'Activation convention', ['Natural SGD', 'Equal length'], 0, i => { mode = i; draw() })
  draw()
}

export async function cases(box) {
  const [{cases}, notes] = await Promise.all([load('scan'),names()])
  const list = ['004','006','075','003','043','098']
  let unit = list[0], mode = 0
  box.innerHTML = '<div class="tools"><div class="chooser"></div><div class="mode"></div></div>' +
    '<p class="subtle"></p><div class="excerpts"></div><details class="label-box">' +
    '<summary>Show the hypothesis</summary><div></div></details>'
  function draw() {
    const signal = ['impact','sgd','equal'][mode]
    $('.subtle', box).textContent = ['Representation log-odds change along one decoder direction',
      'Signed coefficient of the natural SGD update', 'Signed coefficient at equal update length'][mode]
    $('.excerpts', box).innerHTML = ['positive','negative'].map((sign, j) => {
      const rows = cases[unit][signal+'/'+sign]
      return '<div class="' + sign + '"><h5>' + (j ? 'Lowest' : 'Highest') + ' scores</h5>' + rows.map(row =>
        '<a href="./explorer.html#tokens/scan/' + row[0] + '">' +
        snippet(row, 27, 17) + '<div class="row"><span class="small">Token ' + row[0] +
        ' ↗</span><span class="num">' + (j ? '−' : '+') + number(Math.abs(row[4])) + '</span></div></a>'
      ).join('') + '</div>'
    }).join('')
    const note = notes[unit]
    $('.label-box div', box).innerHTML = '<p><b>' + esc(note.title) + '</b> · ' + esc(note.confidence) +
      ' confidence</p><p>' + esc(note.hypothesis) + '</p><p>' + esc(note.limitation) + '</p><a href="' +
      link(unit) + '">All evidence for Unit ' + unit + ' ↗</a>'
  }
  select($('.chooser', box), 'Unit', list, 0, i => { unit = list[i]; draw() })
  tabs($('.mode', box), 'Evidence list', ['Decoder', 'Natural SGD', 'Equal length'], 0, i => { mode=i; draw() })
  draw()
}

export async function mixer(box) {
  const [data, examples] = await Promise.all([load('composition'),load('examples')])
  let source = 0, probe = 0, products
  const off = new Set()
  const destinations = ['Space before 7','Space before 20','“␣<<” after =',
    '# before the LCM','# before the GCD','# before Total']
  box.innerHTML = '<div class="tools"><h4>Build a prediction</h4><button class="reset">Restore all units</button></div>' +
    '<div class="chooser"></div><div class="mix-equation"></div>' +
    '<span class="small">Six largest contributions by magnitude · change in log-odds × 1,000</span>' +
    '<div class="contributions"></div><div class="row summary" aria-live="polite"></div>' +
    '<div class="annotation">This is a first-order reconstruction of the representation effect on a scan position. ' +
    'Toggle a unit to omit its term from the sum. The training runs below measure actual interventions. ' +
    '<a href="./article/composition.json">Data</a></div>'
  function update() {
    const total = products.reduce((sum,x,i) => sum + (off.has(i) ? 0 : x), 0)
    $('.summary', box).innerHTML = '<div><b>' + (256-off.size) + ' units included</b><br>' +
      '<a href="./explorer.html#tokens/scan/' + data.sources[source] + '">Explore source ' + data.sources[source] +
      ' ↗</a></div><span class="total">' + signed(total, 3) + '</span>'
    $('.reset', box).disabled = !off.size
  }
  function draw() {
    off.clear()
    $('.mix-equation', box).innerHTML = '<span>Train on</span>' + snippet(examples[source].source,20) +
      '<span>Score at</span>' + snippet(data.probes[probe],22)
    products = data.coefficients[source].map((a,k) => 1000*a*data.effects[probe][k])
    const order = [...products.keys()].sort((a,b) => Math.abs(products[b])-Math.abs(products[a]))
    const max = Math.abs(products[order[0]])
    const contrib = $('.contributions', box)
    contrib.innerHTML = order.slice(0,6).map(i => {
      const id = axis(i+1), v = products[i]
      return '<div class="contrib ' + direction(v) + '"><input type="checkbox" aria-label="Include unit ' +
        id + '" checked data-index="' + i + '"><a href="' + link(i+1) + '">Unit ' + id + '</a>' +
        biBar(v, max) + '<span class="num">' + signed(v,3) + '</span></div>'
    }).join('') + '<div class="row small">Other 250 units combined <span>' +
      signed(order.slice(6).reduce((v,i) => v+products[i],0),3) + '</span></div>'
    contrib.onchange = event => {
      const input = event.target
      if (input.checked) off.delete(+input.dataset.index)
      else off.add(+input.dataset.index)
      input.parentElement.classList.toggle('off', !input.checked)
      update()
    }
    update()
  }
  select($('.chooser', box), 'Source', ['Space','Digit','#'], 0, i => { source=i; draw() })
  select($('.chooser', box), 'Destination', destinations, 0, i => { probe=i; draw() })
  $('.reset', box).onclick = draw
  draw()
}
