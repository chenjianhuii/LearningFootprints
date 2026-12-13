import { $, $$, load, reduceMotion } from './shared.js'
import { armNames, arms, palette } from './training.js'

// Progress along a segment of the 16-second timeline, with soft starts and stops.
function easeAt(time, start, end) {
  const p = Math.min(1, Math.max(0, (time-start)/(end-start)))
  return p*p*(3-2*p)
}

function wire(group, path, ink) {
  const ns = group.namespaceURI
  const track = document.createElementNS(ns, 'path')
  track.setAttribute('d', path)
  track.setAttribute('stroke', '#d6dcd4')
  track.setAttribute('stroke-width', '1.4')
  group.append(track)
  const line = track.cloneNode()
  line.setAttribute('stroke', ink)
  line.setAttribute('stroke-width', '2.3')
  line.setAttribute('pathLength', '1')
  line.setAttribute('stroke-dasharray', '1 1')
  const pulse = document.createElementNS(ns, 'circle')
  pulse.setAttribute('fill', ink)
  pulse.setAttribute('stroke', ink)
  pulse.setAttribute('stroke-opacity', '.14')
  pulse.setAttribute('stroke-width', '8')
  pulse.setAttribute('r', '4.5')
  group.append(line, pulse)
  const length = line.getTotalLength()
  return p => {
    line.setAttribute('stroke-dashoffset', 1-p)
    pulse.style.opacity = p > 0 && p < 1 ? 1 : 0
    if (p > 0 && p < 1) {
      const {x,y} = line.getPointAtLength(p*length)
      pulse.setAttribute('cx', x)
      pulse.setAttribute('cy', y)
    }
  }
}

function learningPaths(group) {
  return [43, 93, 143, 193, 243].map((y,i) => {
    const featured = i === 1 || i === 3
    const color = i === 1 ? 'var(--rust)' : i === 3 ? 'var(--blue)' : '#9ea99f'
    const branch = document.createElementNS(group.namespaceURI, 'g')
    group.append(branch)
    const incoming = wire(branch, 'M85 143 C143 143 153 '+y+' 222 '+y, color)
    const outgoing = wire(branch, 'M222 '+y+' C291 '+y+' 301 143 359 143', color)
    const node = document.createElementNS(group.namespaceURI, 'g')
    node.setAttribute('transform', 'translate(222 '+y+')')
    node.innerHTML = featured ?
      '<circle r="20" fill="#fffefa" stroke="#cbd4cc"/><circle class="lit" r="20" fill="'+color+'"/>' +
      '<text y="5" font-weight="650">'+(i===1?'004':'003')+'</text>' :
      '<circle r="10" fill="#fffefa" stroke="#cbd4cc"/><circle r="3" fill="#b2bdb4"/>'
    branch.append(node)
    const lit = $('.lit',node), label = $('text',node)
    return (t,edit) => {
      const delay = i === 3 && !edit ? .55 : 0
      const strength = featured ? easeAt(t,1.72+delay,2.16+delay) : 0
      incoming(featured ? easeAt(t,.75+delay,2.08+delay) : 0)
      outgoing(featured ? easeAt(t,edit?2.8:2.1+delay,edit?4.1:3.6+delay) : 0)
      if (featured) {
        lit.style.opacity = strength
        label.setAttribute('fill', strength>.48 ? 'white' : '#737e76')
        const zoom = edit && i===1 ? easeAt(t,2.1,2.7)-easeAt(t,2.7,3.5) : 0
        node.setAttribute('transform','translate(222 '+y+') scale('+(1+.17*zoom)+')')
      }
    }
  })
}

// Use the same measured 100× numeric-spacing comparison as the relative view of Figure 9.
function trajectory(plot, tracks) {
  const rows = arms.map(arm => tracks['4/100/004_numeric_all/'+arm])
  const x = j => 33 + 8.55*j, y = n => 135 - n*.88
  let markup = '<text class="plot-title" x="4" y="21">Numeric spacing</text>' +
    '<text class="plot-note" x="4" y="42">Δ log-odds × 1,000 vs. ordinary SGD</text>'
  for (const n of [80,0,-80]) {
    markup += '<path d="M33 '+y(n)+'h171" stroke="#d8d9ce" fill="none"/>' +
      '<text class="plot-note" x="26" y="'+(y(n)+4)+'" text-anchor="end">'+n+'</text>'
  }
  markup += '<text x="33" y="231">0</text><text x="118" y="231" text-anchor="middle">Training steps</text>' +
            '<text x="204" y="231" text-anchor="middle">20</text>'
  const offsets = [4,15,4,-9]
  rows.forEach((row,i) => {
    const points = row.map((v,j) => [x(j),y(1000*(v-rows[1][j]))])
    markup += '<polyline points="'+points.join(' ')+'" fill="none" stroke="'+palette[i]+'" stroke-width="2.4" stroke-linejoin="round"/>' +
      '<text class="curve-name" x="213" y="'+(points.at(-1)[1]+offsets[i])+'" fill="'+palette[i]+'">'+armNames[i]+'</text>'
  })
  plot.innerHTML = markup
  // A single clipping edge keeps the four trajectories at the same training step.
  const curves = $$('polyline',plot), names = $$('.curve-name',plot)
  return t => {
    const p = easeAt(t,4.05,6.85)
    for (const curve of curves) curve.style.clipPath = 'inset(0 '+(300-x(20*p))+'px 0 0) view-box'
    for (const name of names) name.style.opacity = easeAt(t,6.35,7.1)
  }
}

export async function film(figure) {
  const {tracks} = await load('training')
  const box = $('.lesson',figure)
  box.hidden = false
  const flow = learningPaths($('.wires',box))
  const plot = trajectory($('.effect-plot',box),tracks)
  const play = $('.lesson-play',box), seek = $('input',box)
  const chapters = $$('.chapters button',box)
  const source = $('.source-signal',box), scale = $('.scale-tag',box)
  const input = $('.in-update',box), output = $('.out-update',box)
  const numeric = $('.numeric',box), indent = $('.indent',box)
  let time = reduceMotion.matches ? 7.95 : 0, frame, last, scene, shownSecond
  let playing = !reduceMotion.matches, visible = false

  function render(at) {
    time = Math.max(0, Math.min(16,at))
    const edit = time >= 8, t = edit ? time-8 : time
    if (edit !== scene) {
      scene = edit
      box.dataset.scene = edit ? 'edit' : 'read'
      chapters.forEach((button,i) => button.setAttribute('aria-pressed', i===Number(edit)))
      $('.lesson-head strong',box).textContent = edit ? 'Edit one unit' : 'Read the update'
      $('.output-label',box).textContent = edit ? 'Edited' : 'Reconstructed'
      $('.variable',output).textContent = edit ? 'u′' : 'û'
      $('.lesson-math',box).innerHTML = edit ? 'u′ = u + (λ − 1) a<sub>4</sub> d<sub>4</sub>' : 'a = Eu &nbsp; · &nbsp; û = Da'
      $('.lesson-copy',box).textContent = edit ?
        'Scale Unit 004 by λ. A value of 2 doubles its contribution and 0 removes it.' :
        'The encoder reads each unit’s strength. The decoder combines their effects.'
    }
    const drop = easeAt(t,.12,.88)
    source.setAttribute('cy',70+38*drop)
    source.style.opacity = drop>0 && drop<1 ? 1 : 0
    input.style.opacity = .5+.5*drop
    output.style.opacity = .45+.55*easeAt(t,3.2,4.1)
    for (const draw of flow) draw(t,edit)
    scale.style.opacity = edit ? easeAt(t,2.05,2.68) : 0
    if (edit) plot(t)
    else {
      numeric.style.opacity = .22+.78*easeAt(t,2.25,3.7)
      indent.style.opacity = .22+.78*easeAt(t,3.9,5.35)
    }
    seek.value = time.toFixed(2)
    const seconds = Math.floor(time)
    if (seconds !== shownSecond) {
      shownSecond = seconds
      $('output',box).textContent = '0:'+String(seconds).padStart(2,'0')+' / 0:16'
    }
  }

  function tick(now) {
    render(time + (now-last)/1000)
    last = now
    if (time>=16) { playing=false; sync() }
    else frame=requestAnimationFrame(tick)
  }
  function sync() {
    cancelAnimationFrame(frame)
    play.textContent = playing ? 'Pause' : 'Play'
    if (playing && visible && !document.hidden) {
      last=performance.now()
      frame=requestAnimationFrame(tick)
    }
  }
  play.onclick = () => {
    if (time>=16) render(0)
    playing=!playing
    sync()
  }
  $('.lesson-replay',box).onclick = () => { render(0); playing=true; sync() }
  seek.oninput = () => { playing=false; render(seek.valueAsNumber); sync() }
  chapters.forEach((button,i) => {
    button.onclick = () => {
      playing=!reduceMotion.matches
      render(playing ? i*8 : i===0 ? 7.95 : 16)
      sync()
    }
  })
  reduceMotion.addEventListener('change', () => {
    if (reduceMotion.matches) { playing=false; render(scene?16:7.95); sync() }
  })
  document.addEventListener('visibilitychange',sync)
  new IntersectionObserver(([entry]) => {
    visible = entry.intersectionRatio >= .35
    sync()
  }, {threshold:.35}).observe(box)
  render(time)
  sync()
}
