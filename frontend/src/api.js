// Thin fetch wrapper around the Python backend.
// - Every request carries a per-browser session id, so the backend keeps one workspace per user.
// - The backend is found automatically: through the dev-server proxy (/api) or directly on port 8000
//   (e.g. when the page is served by another static server).
// - When the backend is not running, calls fail with BackendDown so the UI can show a clear message
//   and reconnect, instead of an opaque "500" or "Failed to fetch".

const KEY = 'scs-session-id'
function makeId() {
  try { if (globalThis.crypto?.randomUUID) return crypto.randomUUID() } catch { /* insecure context */ }
  return 's' + Math.random().toString(36).slice(2) + Date.now().toString(36)
}
export const sessionId = (() => {
  try {
    let id = localStorage.getItem(KEY)
    if (!id) { id = makeId(); localStorage.setItem(KEY, id) }
    return id
  } catch {
    return makeId() // storage blocked (e.g. some embedded browsers): session lasts until reload
  }
})()

export class BackendDown extends Error {
  constructor() {
    super("The analysis engine (Python backend) is not running. Open Miyan's Lab Spectral Classifier Studio (the app in the project folder) — this page reconnects automatically.")
    this.name = 'BackendDown'
  }
}

const CANDIDATES = ['/api', 'http://127.0.0.1:8000/api', 'http://localhost:8000/api']
let base = null
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

async function ping(b, ms = 2500) {
  const ctl = new AbortController()
  const t = setTimeout(() => ctl.abort(), ms)
  try {
    const r = await fetch(`${b}/health`, { signal: ctl.signal, cache: 'no-store' })
    if (!r.ok) return false
    return (await r.json()).ok === true
  } catch {
    return false
  } finally {
    clearTimeout(t)
  }
}

/** Find a reachable backend; throws BackendDown if none answers. */
export async function connect() {
  for (const b of CANDIDATES) {
    if (b === '/api' && !location.protocol.startsWith('http')) continue
    if (await ping(b)) { base = b; return b }
  }
  base = null
  throw new BackendDown()
}

/** Keep trying to connect for up to `timeoutMs`. */
export async function waitForBackend(timeoutMs = 20000) {
  const end = Date.now() + timeoutMs
  for (;;) {
    try { return await connect() } catch (e) {
      if (Date.now() > end) throw e
      await sleep(1000)
    }
  }
}

async function request(path, opts = {}) {
  if (!base) await connect()
  let res
  try {
    res = await fetch(`${base}${path}`, { ...opts, headers: { 'X-Session-Id': sessionId, ...(opts.headers || {}) } })
  } catch {
    base = null
    throw new BackendDown()
  }
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    let isJson = false
    try {
      const j = await res.clone().json()
      isJson = true
      if (j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch { /* not JSON */ }
    // a dev-server proxy answers 5xx without JSON when the backend is down
    if (!isJson && res.status >= 500 && !(await ping(base))) {
      base = null
      throw new BackendDown()
    }
    throw new Error(msg)
  }
  return res
}

export async function get(path) {
  return (await request(path)).json()
}

export async function send(path, body = {}, method = 'POST') {
  const res = await request(path, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: method === 'DELETE' ? undefined : JSON.stringify(body),
  })
  return res.json()
}

export async function upload(files, onProgress, classId = null) {
  // files: [{file, path}] — sent in batches to stay below multipart limits
  const BATCH = 150
  let last = null
  const errors = []
  let added = 0
  const folders = new Set()
  const labels = new Set()
  let warning = null
  for (let i = 0; i < files.length; i += BATCH) {
    const fd = new FormData()
    files.slice(i, i + BATCH).forEach(({ file, path }) => {
      fd.append('files', file, file.name)
      fd.append('paths', path || file.name)
    })
    if (classId) fd.append('class_id', classId)
    last = await (await request('/upload', { method: 'POST', body: fd })).json()
    errors.push(...last.errors)
    added += last.added
    last.suggest.folders.forEach((f) => folders.add(f))
    last.suggest.labels.forEach((f) => labels.add(f))
    warning = last.warning
    onProgress?.(Math.min(files.length, i + BATCH), files.length)
  }
  return { ...last, errors, added, warning, suggest: { folders: [...folders], labels: [...labels] } }
}

export async function download(path, body, fallbackName) {
  const res = await request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const blob = await res.blob()
  const cd = res.headers.get('Content-Disposition') || ''
  const m = cd.match(/filename="?([^"]+)"?/)
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = m ? m[1] : fallbackName
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}
