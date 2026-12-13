export const $ = (selector, parent = document) => parent.querySelector(selector)
export const $$ = (selector, parent = document) => [...parent.querySelectorAll(selector)]
export const esc = text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
export const count = n => n.toLocaleString('en-US')
export const pct = (v, digits = 1) => (v * 100).toFixed(digits) + '%'
export const signed = (v, decimals = 2) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(decimals)
export const axis = id => String(id).padStart(3, '0')
export const span = t => esc(t.replaceAll('\r', '').replaceAll('\n', '↵').replaceAll('\t', '⇥').replaceAll(' ', '␣'))
export const direction = v => v >= 0 ? 'rise' : 'fall'
export const parts = ['Total', 'Representation', 'Readout']
export const keys = ['total', 'rep', 'error']
export const domainNames = ['GSM samples', 'GSM answers', 'Hard samples', 'Hard answers', 'Instruction', 'Pretrain', 'Code']
export const longDomains = ['GSM8K samples', 'GSM8K references', 'Hard math samples', 'Hard math references', 'Instruction', 'Pretrain', 'Code']
export const colors = ['#bb5023', '#23699d', '#347661', '#77716b']
export const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)')
const files = new Map()
export function load(file) {
  const url = file.startsWith('../') ? file : './' + file + '.json'
  if (!files.has(url)) {
    files.set(url, fetch(new URL(url, import.meta.url)).then(response => {
      if (!response.ok) throw Error('Could not load ' + file)
      return response.json()
    }))
  }
  return files.get(url)
}

export const snippet = ([, left, token, right], len = 29, after = 19) =>
  '<code class="snip">' + (left.length > len ? '…' : '') + esc(left.slice(-len).replace(/\r/g, '')) +
  '<mark>' + span(token) + '</mark>' + esc(right.slice(0, after).replace(/\r/g, '')) +
  (right.length > after ? '…' : '') + '</code>'

export function tabs(parent, label, names, initial, update) {
  parent.classList.add('switch')
  parent.setAttribute('role', 'group')
  parent.setAttribute('aria-label', label)
  const buttons = names.map((name, i) => {
    const btn = document.createElement('button')
    btn.textContent = name
    btn.setAttribute('aria-pressed', initial === i)
    btn.onclick = () => {
      for (const el of buttons) el.setAttribute('aria-pressed', el === btn)
      update(i)
    }
    return btn
  })
  parent.replaceChildren(...buttons)
}

export function select(parent, label, names, initial, update) {
  const wrapper = document.createElement('label')
  const field = document.createElement('select')
  wrapper.append(label, field)
  names.forEach((name, i) => field.add(new Option(name, String(i))))
  field.selectedIndex = initial
  field.onchange = () => update(field.selectedIndex)
  parent.append(wrapper)
  return field
}

export function watchSize(node, draw) {
  let width = -1
  const observer = new ResizeObserver(([entry]) => {
    const w = Math.floor(entry.contentRect.width)
    if (w && w !== width) { width = w; draw(w) }
  })
  observer.observe(node)
}

export function legend(names, palette = colors) {
  return names.map((name, i) =>
    '<span><i class="key" style="--color:' + palette[i] + '"></i>' + name + '</span>').join('')
}

export function tick(x1, y1, x2, y2, zero = false) {
  return '<line class="' + (zero ? 'zero' : 'tick') + '" x1="' + x1 + '" y1="' + y1 +
         '" x2="' + x2 + '" y2="' + y2 + '"/>'
}

export function label(x, y, text, align = 'middle') {
  return '<text x="' + x + '" y="' + y + '" text-anchor="' + align + '">' + esc(text) + '</text>'
}

export function svg(width, height, title, html) {
  return '<svg class="plot" role="img" aria-label="' + esc(title) + '" viewBox="0 0 ' +
         width + ' ' + height + '">' + html + '</svg>'
}

// All line charts use measured points. No curve fitting or interpolation of the values.
export function lines(container, {title, labels, series, ticks, format, color = colors,
                                 cursor = -1, end = -1, dots = true, height = 260, onPick}) {
  const w = Math.max(240, container.clientWidth)
  const h = w < 480 ? height * .84 : height
  const left = Math.max(...ticks.map(t => String(format(t)).length)) * 7.5 + 12
  const right = w - 23, bottom = h - 32, top = 18
  const x = i => left + (right - left) * i / (labels.length - 1)
  const y = n => bottom - (bottom - top) * (n - ticks[0]) / (ticks.at(-1) - ticks[0])
  let out = ticks.map(t => tick(left, y(t), right, y(t), t === 0) +
                         label(left - 9, y(t) + 4, format(t), 'end')).join('')
  labels.forEach((name, i) => {
    if (name !== '') out += label(x(i), bottom + 22, name)
  })
  if (cursor >= 0) out += tick(x(cursor), top, x(cursor), bottom, true)
  series.forEach((values, k) => {
    const data = end < 0 ? values : values.slice(0, end + 1)
    const points = data.map((v, i) => [x(i), y(v)].join(',')).join(' ')
    out += '<polyline fill="none" stroke-linejoin="round" stroke-width="2.3" stroke="' + color[k] +
           '" points="' + points + '" />'
    data.forEach((v, i) => {
      if (dots || cursor === i || end === i) {
        out += '<circle r="' + (cursor === i ? 5 : 3.6) + '" cx="' + x(i) + '" cy="' + y(v) +
               '" fill="' + color[k] + '" stroke="#fffefa" stroke-width="1.5"/>'
      }
    })
  })
  container.innerHTML = svg(w, h, title, out)
  if (onPick) {
    container.style.cursor = 'crosshair'
    container.onclick = event => {
      const offset = event.clientX - container.getBoundingClientRect().left - left
      onPick(Math.min(labels.length - 1, Math.max(0, Math.round(offset / (right-left) * (labels.length-1)))))
    }
  }
}

export function heatmap(node, {title, rows, columns, corner, values, selected, format,
                                domain = [0, 1], lowBetter = false, style = '', summary = false, pick}) {
  const cell = (v, i, j) => {
    const f = Math.max(0, Math.min(1, (v - domain[0]) / (domain[1] - domain[0])))
    const strength = lowBetter ? 1 - f : f
    const bg = [240, 244, 236].map((v, k) => Math.round(v + strength * ([20, 85, 74][k] - v)))
    const active = selected[0] === i && selected[1] === j
    const name = [rows[i], columns[j].replaceAll('<br>', ' ').replaceAll('<wbr>', ''), format(v)].join(', ')
    return '<td><button aria-label="' + name + '" aria-pressed="' + active +
      '" style="background:rgb(' + bg + ');color:' + (strength > .56 ? '#fff' : '#1a2923') +
      '" data-cell="' + i + ',' + j + '">' + format(v) + '</button></td>'
  }
  const body = rows.map((r, i) => '<tr class="' + (summary && i === rows.length-1 ? 'summary' : '') +
    '"><th scope="row">' + r + '</th>' + values[i].map((v, j) => cell(v, i, j)).join('') + '</tr>').join('')
  node.innerHTML = '<table class="matrix ' + style + '" aria-label="' + title + '"><thead><tr><th>' +
    corner + '</th>' + columns.map(c => '<th scope="col">' + c + '</th>').join('') +
    '</tr></thead><tbody>' + body + '</tbody></table>'
  const buttons = $$('button', node)
  for (const b of buttons) {
    b.onclick = () => {
      for (const btn of buttons) btn.setAttribute('aria-pressed', b === btn)
      pick(...b.dataset.cell.split(',').map(Number))
    }
    b.onkeydown = event => {
      const dir = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns.length, ArrowDown: columns.length}[event.key]
      if (dir) {
        event.preventDefault()
        const target = buttons[buttons.indexOf(b) + dir]
        if (target) { target.focus(); target.click() }
      }
    }
  }
  pick(...selected)
}

export function biBar(v, max) {
  const width = 50 * Math.abs(v) / max
  return '<div class="bar bi ' + direction(v) + '"><i style="width:' + width +
         '%;left:' + (v < 0 ? 50-width : 50) + '%"></i></div>'
}
