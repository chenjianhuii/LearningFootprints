import { $, axis, esc, load, tabs, select, snippet } from './shared.js'

const names = () => load('../data/interpretations.json')
const number = v => Math.abs(v) < .0001 ? v.toExponential(2) : v.toPrecision(3)
const link = id => './explorer.html#axes/' + axis(id)

export async function cases(box) {
  const [{cases}, notes] = await Promise.all([load('scan'),names()])
  const list = ['004','006','075','003','043','098']
  let unit = list[0], mode = 0
  box.innerHTML = '<div class="tools"><div class="chooser"></div><div class="mode"></div></div>' +
    '<p class="subtle"></p><div class="excerpts"></div><details class="label-box">' +
    '<summary>Show the hypothesis</summary><div></div></details>'
  function draw() {
    const signal = mode ? 'impact' : 'equal'
    $('.subtle', box).textContent = mode ?
      'Target influence · Change in the highlighted token’s log-odds along the unit’s decoder direction' :
      'Activation · Signed coefficient of the unit when training on the highlighted token at equal update norm'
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
  tabs($('.mode', box), 'Evidence list', ['Equal-norm activations', 'Target influence'], 0, i => { mode=i; draw() })
  draw()
}
