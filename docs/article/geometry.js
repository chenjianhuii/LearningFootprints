import { $, load, tabs, signed } from './shared.js'

export async function walkthrough(box) {
  const {reference_ids, measured, predicted, weights} = await load('walkthrough')
  const names = ['max(B -<mark>␣</mark>1','return (res)<mark>␣</mark>','and<mark>␣(</mark>a + b','j + k &amp;=<mark>␣</mark>2']
  const prompts = ['27 kg +<mark>␣</mark>20','3x =<mark>␣(</mark>36','1/4 =<mark>␣</mark>3','1/4 =<mark>␣(</mark>12']
  const captions = [
    'Read across the row labeled “New token”. In the two visible columns, our space pushes one score up and the other down. Do any of the rows above look similar?',
    'The top two rows move the same way as our space. The third moves the other way and has a negative weight in the fit. The fit uses all 32,770 visible columns.',
    'Carry those same weights across to the hidden columns. The prediction uses all 1,000 references, including the other 997 rows and the centering adjustment.',
    'Both signs came out right. The predictor overshot the size of each change. In the next plot you can inspect all the tokens around these two gaps.'
  ]
  box.innerHTML = '<div class="tools"><h4>Two missing cells</h4><div class="steps"></div></div>' +
    '<div class="sheet"></div><div class="row"><div class="small">Change in log-odds × 1,000</div><button class="action">Fit weights →</button></div>' +
    '<div class="annotation" aria-live="polite"></div>'
  const stages = ['1. Observe','2. Fit','3. Predict','4. Check']
  const cell = value => value === undefined ? '<td class="missing">?</td>' :
    '<td class="' + (value > 0 ? 'rise' : 'fall') + '">' + signed(value,1) + '</td>'
  function draw(step) {
    let html = '<table><thead><tr><th></th><th colspan="2">Observed</th><th colspan="2">Hidden</th></tr><tr><th>Train on</th>' +
      prompts.map(text => '<th><code>' + text + '</code></th>').join('') +
      '</tr></thead><tbody>'
    for (const [i, row] of measured.entries()) {
      const name = '<code>' + names[i] + '</code>'
      const heading = i < 3 ? '<a href="./explorer.html#tokens/scan/' + reference_ids[i] + '">' + name +
        '</a><small>' + (step >= 1 ? '× ' + signed(weights[i],3) : 'Reference ' + (i+1)) + '</small>' :
        name + '<small>New token</small>'
      html += '<tr><th scope="row">' + heading + '</th>' + row.map((v,j) =>
        cell(i === 3 && j >= 2 && step < 3 ? undefined : v*1000)).join('') + '</tr>'
    }
    html += '<tr><th>Prediction</th><td colspan="2"></td>' +
      (step >= 2 ? predicted.map(v => cell(v*1000)).join('') : '<td colspan="2">—</td>') + '</tr></tbody></table>'
    $('.sheet',box).innerHTML = html
    $('.annotation',box).textContent = captions[step]
    const action = $('.action',box)
    action.textContent = ['Fit weights →','Predict →','Check →','Start over ↻'][step]
    action.onclick = () => $('.steps',box).children[(step+1)%4].click()
  }
  tabs($('.steps',box),'How the predictor works',stages,0,draw)
  draw(0)
}
