// Chart tokens. Categorical order is the validated reference palette (light mode);
// colour follows the class (stored colour index), never its rank, so removing a class
// never repaints the others. Classes 9–16 reuse hues with a different marker symbol.
export const PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
export const SYMBOLS = ['circle', 'square', 'diamond', 'triangle-up', 'triangle-down', 'cross', 'x', 'star']
export const INK = '#191919'
export const INK2 = '#666666'
export const GRID = '#e7e7e7'
export const AXIS = '#c2c2c2'
export const UNASSIGNED = '#9c9c9c'
export const BLUE_RAMP = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
export const STATUS = { good: '#0aac23', warning: '#fbb315', serious: '#f18a59', critical: '#dc3c3d' }

export const classColor = (idx) => (idx == null || idx < 0 ? UNASSIGNED : PALETTE[idx % 8])
export const classSymbol = (idx) => (idx == null || idx < 0 ? 'circle' : SYMBOLS[(idx + Math.floor(idx / 8)) % 8])

export function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`
}

const axisBase = {
  gridcolor: GRID,
  linecolor: AXIS,
  zerolinecolor: GRID,
  tickfont: { color: INK2, size: 11 },
  title: { font: { color: INK2, size: 12 } },
  automargin: true,
  showline: true,
}

export function baseLayout(overrides = {}) {
  const { xaxis = {}, yaxis = {}, ...rest } = overrides
  return {
    autosize: true,
    paper_bgcolor: '#ffffff',
    plot_bgcolor: '#ffffff',
    font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: INK },
    margin: { l: 56, r: 16, t: 16, b: 48 },
    hoverlabel: { bgcolor: '#ffffff', bordercolor: '#d9d9d9', font: { color: INK, size: 12 } },
    legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { color: INK2, size: 11 } },
    xaxis: { ...axisBase, ...xaxis, title: { ...axisBase.title, ...(xaxis.title || {}) } },
    yaxis: { ...axisBase, ...yaxis, title: { ...axisBase.title, ...(yaxis.title || {}) } },
    ...rest,
  }
}

export const axisStyle = axisBase
export const RAMAN_X = 'Raman shift (cm⁻¹)'

// 95 % confidence ellipse of 2-D points (chi² with 2 dof = 5.991)
export function ellipse(xs, ys, n = 72) {
  const m = xs.length
  if (m < 3) return null
  const mx = xs.reduce((a, b) => a + b, 0) / m
  const my = ys.reduce((a, b) => a + b, 0) / m
  let sxx = 0, syy = 0, sxy = 0
  for (let i = 0; i < m; i++) {
    const dx = xs[i] - mx, dy = ys[i] - my
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy
  }
  sxx /= m - 1; syy /= m - 1; sxy /= m - 1
  const tr = sxx + syy, det = sxx * syy - sxy * sxy
  const l1 = tr / 2 + Math.sqrt(Math.max(0, (tr * tr) / 4 - det))
  const l2 = tr / 2 - Math.sqrt(Math.max(0, (tr * tr) / 4 - det))
  const theta = Math.abs(sxy) < 1e-12 ? (sxx >= syy ? 0 : Math.PI / 2) : Math.atan2(l1 - sxx, sxy)
  const k = Math.sqrt(5.991)
  const a = k * Math.sqrt(Math.max(l1, 0)), b = k * Math.sqrt(Math.max(l2, 0))
  const ex = [], ey = []
  for (let i = 0; i <= n; i++) {
    const t = (2 * Math.PI * i) / n
    const c = Math.cos(t) * a, s = Math.sin(t) * b
    ex.push(mx + c * Math.cos(theta) - s * Math.sin(theta))
    ey.push(my + c * Math.sin(theta) + s * Math.cos(theta))
  }
  return { x: ex, y: ey }
}

export const fmtPct = (v, d = 1) => (v == null || Number.isNaN(v) ? '—' : `${(100 * v).toFixed(d)}%`)
export const fmtNum = (v, d = 3) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d))
export function fmtSci(v) {
  if (v == null) return '—'
  const a = Math.abs(v)
  if (a !== 0 && (a < 1e-2 || a >= 1e4)) return v.toExponential(1).replace('e+', 'e')
  return Number(v.toPrecision(3)).toString()
}
