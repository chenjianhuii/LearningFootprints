import { $, load, tabs, signed, pct, svg, tick, label, colors } from './shared.js'

// A change of coordinates in the two-coefficient plane. Rotate the decoder
// columns with the same orthogonal transform so their combined effect is fixed.
export async function rotation(box) {
  const {coefficients, effects} = await load('composition')
  const [x,y] = [coefficients[0][3], coefficients[0][5]]
  const probes = [effects[0], effects[3]]
  box.innerHTML = '<div class="tools"><h4>Turn the axes</h4><button>Align with units 004 and 006</button></div>' +
    '<div class="geometry"><div class="drawing"></div><div><div class="kicker">Change in log-odds × 1,000</div>' +
    '<div class="sums"></div></div></div><div class="track"><label for="angle">Angle</label>' +
    '<input id="angle" type="range" min="-90" max="90" value="35"><output for="angle"></output></div>' +
    '<div class="subtle">The dark dot is the original pair of coefficients. Each score column adds up to the same number at every angle.</div>'
  const slider = $('input',box)
  const scale = 125/Math.hypot(x,y)
  const px = v => 170 + v*scale
  const py = v => 150 - v*scale
  function segment(x1,y1,x2,y2,color,width,dash = '') {
    return '<line stroke="' + color + '" stroke-width="' + width + '" stroke-linecap="round" ' +
      'stroke-dasharray="' + dash + '" x1="' + px(x1) + '" y1="' + py(y1) +
      '" x2="' + px(x2) + '" y2="' + py(y2) + '"/>'
  }
  function draw() {
    const angle = slider.valueAsNumber
    const r = angle*Math.PI/180, c = Math.cos(r), s = Math.sin(r)
    const a = c*x+s*y, b = -s*x+c*y
    const u = a*c, v = a*s, size = 139/scale
    let plot = ''
    for (let j=-4;j<=4;j++) {
      plot += tick(20,150+30*j,320,150+30*j) + tick(170+30*j,17,170+30*j,283)
    }
    plot += '<circle cx="170" cy="150" r="125" fill="none" stroke="#bdc6b8" stroke-dasharray="3 5"/>'
    plot += segment(-size*c,-size*s,size*c,size*s,colors[0],1.4,'5 4') +
            segment(size*s,-size*c,-size*s,size*c,colors[1],1.4,'5 4') +
            segment(0,0,x,y,'#1e3d33',1.6) +
            segment(0,0,u,v,colors[0],5) + segment(u,v,x,y,colors[1],5) +
            '<circle cx="170" cy="150" r="4" fill="#fff" stroke="#23382f" stroke-width="1.5"/>' +
            '<circle cx="' + px(x) + '" cy="' + py(y) + '" r="6" stroke="#fff" stroke-width="2" fill="#1e3d33"/>' +
            label(165,171,'0','end')
    $('.drawing',box).innerHTML = svg(340,300,'Two rotated components meet at the fixed source point.',plot)
    const terms = probes.map(row => [a*(row[3]*c+row[5]*s)*1000, b*(row[5]*c-row[3]*s)*1000])
    const name = angle === 0 ? ['004','006'] : ['A','B']
    const h = '<tr><th>Direction</th><th>Space</th><th>Comment</th></tr>'
    const body = [a,b].map((coef,i) => '<tr><th style="color:'+colors[i]+'">' + name[i] +
      '<small> × ' + signed(coef,4) + '</small></th>' + terms.map(pair =>
        '<td>' + signed(pair[i],3) + '</td>').join('') + '</tr>').join('')
    $('.sums',box).innerHTML = '<table><thead>'+h+'</thead><tbody>'+body+
      '<tr><th>Sum</th>' + terms.map(([f,g])=>'<th>'+signed(f+g,3)+'</th>').join('') +
      '</tr></tbody></table><p class="subtle">The columns score the space in <code>remaining_trays +␣7</code> and the <code>#</code> before a Python comment.</p>'
    $('output',box).textContent = angle + '°'
  }
  slider.oninput = draw
  $('button',box).onclick = () => { slider.value = 0; draw() }
  draw()
}

export async function retention(box) {
  const {cover, fixed} = await load('stability')
  box.innerHTML = '<div class="tools"><h4>Keep the same 96 directions</h4><div class="pick"></div></div>' +
    '<div class="meter"><div></div></div><div class="row"><strong></strong><span>of variation explained</span></div>' +
    '<div class="annotation" aria-live="polite"></div>'
  function draw(i) {
    const value = i ? fixed[1] : cover[1][1]
    $('.meter div',box).style.width = pct(value,4)
    $('strong',box).textContent = pct(value,2)
    $('.annotation',box).innerHTML = (i ?
      'Use the original 256 amounts and set 160 to zero. The remaining terms lose some of the cancellations that made the full sum work.' :
      'Use the whole measured row to choose new amounts that minimize the squared error. This is the projection in Figure 5.') +
      ' <a href="./article/stability.json">Data</a>'
  }
  tabs($('.pick',box),'How to reconstruct with 96 units',['Refit amounts','Keep amounts'],0,draw)
  draw(0)
}

// The four columns are actual probes. Keep hidden measurements out of the
// display until the last step, just as in evaluation.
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
