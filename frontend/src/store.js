import { create } from 'zustand'
import * as api from './api'

let toastId = 0
let bootPromise = null
let reconnecting = false
let heartbeat = null
export const APP_NAME = "Miyan's Lab Spectral Classifier Studio"
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const clone = (o) => (typeof structuredClone === 'function' ? structuredClone(o) : JSON.parse(JSON.stringify(o)))

export const STEPS = [
  { key: 'data', label: 'Data & classes', short: 'Data', desc: 'Load and label spectra',
    hint: 'Add your spectra, then sort them into classes by dragging cards onto columns.' },
  { key: 'preprocess', label: 'Preprocessing', short: 'Preprocess', desc: 'Clean the signal',
    hint: 'The standard Raman recipe is already applied. Adjust a step only if the preview looks wrong.' },
  { key: 'explore', label: 'Explore', short: 'Explore', desc: 'See how the classes group',
    hint: 'Check whether the classes form separate groups. Lasso points to select them.' },
  { key: 'features', label: 'Feature selection', short: 'Features', desc: 'Choose the model inputs',
    hint: 'Decide which parts of the spectrum the models use. “Whole spectrum” is a good start.' },
  { key: 'classify', label: 'Classification', short: 'Classify', desc: 'Train and compare models',
    hint: 'Pick a model and press Train. Every run is kept so you can compare them.' },
  { key: 'report', label: 'Report & export', short: 'Report', desc: 'Download the results',
    hint: 'Choose what to include, then download a Word report or Excel workbook.' },
]

export const useStore = create((set, get) => ({
  step: 'data',
  meta: null,
  dataset: { summary: { n_spectra: 0, classes: [] }, spectra: [] },
  selection: new Set(),
  prep: null, // last /preprocess response
  prepConfig: null,
  explore: null,
  exploreConfig: { method: 'pca', n_components: 5, scaling: 'mean', perplexity: 30, pca_components: 20, tsne_dims: 2 },
  fs: null,
  fsConfig: { method: 'none', k: 100, n_components: 10, vip_components: 5, regions: [] },
  classifyConfig: null,
  runs: [],
  currentRun: null,
  toasts: [],
  busy: {},
  connection: 'connecting', // 'connecting' | 'online' | 'offline'
  closed: false, // the user quit the desktop app from this tab
  confirmState: null,

  // ------------------------------------------------------------------ generic
  setStep: (step) => set({ step }),
  setBusy: (k, v) => set((s) => ({ busy: { ...s.busy, [k]: v } })),
  toast: (msg, kind = 'info', ms = 4200) => {
    const id = ++toastId
    set((s) => ({ toasts: [...s.toasts, { id, msg, kind }] }))
    setTimeout(() => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })), ms)
  },
  fail: (e) => {
    if (get().closed) return
    if (e instanceof api.BackendDown) {
      set({ connection: 'offline' })
      get().reconnect()
      return // the connection banner explains what to do
    }
    get().toast(e.message || String(e), 'error', 6500)
  },
  /** In-app replacement for window.confirm (native dialogs are blocked in some embedded browsers). */
  ask: (message, { okLabel = 'Continue', danger = false, title = 'Please confirm' } = {}) =>
    new Promise((resolve) => set({ confirmState: { message, okLabel, danger, title, resolve } })),
  quitApp: async () => {
    if (!(await get().ask('Close the app? Anything you have not downloaded (reports, Excel) will be lost.', { okLabel: 'Quit', danger: true, title: `Quit ${APP_NAME}` }))) return
    set({ closed: true })
    clearInterval(heartbeat)
    try { await api.send('/app/quit') } catch { /* already stopped */ }
  },
  answer: (ok) => {
    const c = get().confirmState
    set({ confirmState: null })
    c?.resolve(ok)
  },

  // ------------------------------------------------------------------ selection (global "data points")
  setSelection: (ids) => set({ selection: new Set(ids) }),
  toggleSelect: (id, additive = true) =>
    set((s) => {
      const n = new Set(additive ? s.selection : [])
      if (s.selection.has(id) && additive) n.delete(id)
      else n.add(id)
      return { selection: n }
    }),
  clearSelection: () => set({ selection: new Set() }),

  // ------------------------------------------------------------------ bootstrap & connection
  /** Load metadata, dataset and runs from the backend once (shared promise, so callers never race). */
  bootstrap: () => {
    if (get().meta) return Promise.resolve()
    if (!bootPromise) {
      bootPromise = (async () => {
        await api.connect()
        const [meta, dataset, runs] = await Promise.all([api.get('/meta'), api.get('/dataset'), api.get('/runs')])
        const models = Object.fromEntries(meta.models.map((m) => [m.key, Object.fromEntries(m.params.map((p) => [p.name, p.default]))]))
        set({
          meta,
          dataset,
          runs: runs.runs,
          connection: 'online',
          prepConfig: clone(meta.preprocess_defaults),
          classifyConfig: {
            model: 'lda',
            params: models,
            scaling: meta.models[0].default_scaling,
            validation: { kind: 'kfold', k: 5, test_size: 0.25, seed: 0 },
            tune: [],
            tune_metric: 'balanced_accuracy',
          },
        })
        if (runs.runs.length) get().loadRun(runs.runs[runs.runs.length - 1].id)
        // desktop-app mode: let the engine know this tab is still open (it stops itself once no tab checks in)
        if (meta.app_mode && !heartbeat) heartbeat = setInterval(() => { if (!get().closed) api.get('/health').catch(() => {}) }, 60000)
      })().finally(() => { bootPromise = null })
    }
    return bootPromise
  },
  /** Called once on page load: keeps retrying until the backend answers. */
  init: async () => {
    for (let attempt = 1; !get().meta; attempt++) {
      try {
        await get().bootstrap()
      } catch {
        set({ connection: attempt >= 3 ? 'offline' : 'connecting' })
        await sleep(1500)
      }
    }
  },
  /** After the backend dropped mid-session: poll until it is back, then resync. */
  reconnect: async () => {
    if (reconnecting || get().closed) return
    reconnecting = true
    try {
      for (;;) {
        if (get().closed) return
        try { await api.connect(); break } catch { await sleep(2000) }
      }
      if (!get().meta) { await get().init(); return }
      const [dataset, runs] = await Promise.all([api.get('/dataset'), api.get('/runs')])
      const lost = get().dataset.spectra.length > 0 && dataset.spectra.length === 0
      get().setDataset(dataset)
      set({ runs: runs.runs, connection: 'online', ...(lost ? { currentRun: null } : {}) })
      get().toast(lost ? 'Reconnected. The analysis engine was restarted, so its data was cleared — please reload your spectra.' : 'Reconnected to the analysis engine.', lost ? 'error' : 'success', 7000)
    } finally {
      reconnecting = false
    }
  },

  // ------------------------------------------------------------------ dataset
  setDataset: (dataset) => {
    const valid = new Set(dataset.spectra.map((s) => s.id))
    set((s) => ({
      dataset,
      selection: new Set([...s.selection].filter((i) => valid.has(i))),
      prep: null,
      explore: null,
      fs: null,
    }))
  },
  applyAssignments: ({ summary, assignments }) =>
    set((s) => ({
      dataset: {
        summary,
        spectra: s.dataset.spectra.map((sp) => (sp.id in assignments ? { ...sp, class_id: assignments[sp.id] } : sp)),
      },
      explore: s.explore ? { ...s.explore, class_ids: s.explore.ids.map((i) => assignments[i] ?? null) } : null,
      fs: null,
      prep: null,
    })),

  assign: async (ids, classId) => {
    if (!ids.length) return
    try {
      get().applyAssignments(await api.send('/assign', { ids, class_id: classId }))
    } catch (e) { get().fail(e) }
  },
  setClassCount: async (n) => {
    try { get().applyAssignments(await api.send('/classes/count', { n })) } catch (e) { get().fail(e) }
  },
  renameClass: async (id, name) => {
    try { get().applyAssignments(await api.send(`/classes/${id}`, { name }, 'PATCH')) } catch (e) { get().fail(e) }
  },
  deleteClass: async (id) => {
    try { get().applyAssignments(await api.send(`/classes/${id}`, {}, 'DELETE')) } catch (e) { get().fail(e) }
  },
  addClass: async () => {
    try { get().applyAssignments(await api.send('/classes', {})) } catch (e) { get().fail(e) }
  },
  autoAssign: async (body) => {
    try {
      const r = await api.send('/auto-assign', body)
      get().applyAssignments(r)
      get().toast(`Assigned ${r.n_assigned} spectra`, 'success')
    } catch (e) { get().fail(e) }
  },
  deleteSpectra: async (ids) => {
    try {
      get().setDataset(await api.send('/spectra/delete', { ids }))
      get().toast(`Removed ${ids.length} spectra`, 'info')
    } catch (e) { get().fail(e) }
  },
  loadDemo: async () => {
    if (get().dataset.spectra.length && !(await get().ask('Replace the current spectra, classes and model runs with the demo dataset?', { okLabel: 'Load demo' }))) return
    get().setBusy('upload', true)
    try {
      if (!get().meta) {
        // backend still starting (or just started): wait for it instead of failing
        set({ connection: 'connecting' })
        await api.waitForBackend(30000)
        await get().bootstrap()
      }
      get().setDataset(await api.send('/demo'))
      set({ runs: [], currentRun: null, selection: new Set(), step: 'data', connection: 'online' })
      get().toast('Loaded the demo dataset: 120 simulated Raman spectra in 3 groups. Continue with “Next: Preprocess”.', 'success', 6000)
    } catch (e) { get().fail(e) } finally { get().setBusy('upload', false) }
  },
  resetAll: async () => {
    try {
      get().setDataset(await api.send('/reset'))
      set({ runs: [], currentRun: null, selection: new Set(), step: 'data' })
    } catch (e) { get().fail(e) }
  },

  // ------------------------------------------------------------------ runs
  setClassifyConfig: (patch) => set((s) => ({ classifyConfig: { ...s.classifyConfig, ...patch } })),
  setModelParams: (model, patch) =>
    set((s) => ({
      classifyConfig: {
        ...s.classifyConfig,
        params: { ...s.classifyConfig.params, [model]: { ...s.classifyConfig.params[model], ...patch } },
      },
    })),
  loadRun: async (id) => {
    try { set({ currentRun: await api.get(`/runs/${id}`) }) } catch (e) { get().fail(e) }
  },
  deleteRun: async (id) => {
    try {
      const r = await api.send(`/runs/${id}`, {}, 'DELETE')
      set((s) => ({ runs: r.runs, currentRun: s.currentRun?.id === id ? null : s.currentRun }))
    } catch (e) { get().fail(e) }
  },
}))

// convenient selectors
export const useClasses = () => useStore((s) => s.dataset.summary.classes || [])
export function classMap(classes) {
  return Object.fromEntries(classes.map((c) => [c.id, c]))
}
