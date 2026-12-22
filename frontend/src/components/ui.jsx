import React, { useEffect, useRef, useState } from 'react'
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, Info, Loader2, X, XCircle } from 'lucide-react'
import { fmtSci } from '../theme'

export function Card({ title, icon: Icon, actions, children, className = '', subtitle, pad = true }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <div className="card-title">
            {Icon && <Icon size={16} />}
            <div>
              <h3>{title}</h3>
              {subtitle && <p className="card-sub">{subtitle}</p>}
            </div>
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      <div className={pad ? 'card-body' : ''}>{children}</div>
    </section>
  )
}

export function Button({ variant = 'default', size, icon: Icon, children, loading, className = '', ...rest }) {
  return (
    <button className={`btn btn-${variant} ${size ? 'btn-' + size : ''} ${className}`} disabled={loading || rest.disabled} {...rest}>
      {loading ? <Loader2 size={15} className="spin" /> : Icon ? <Icon size={15} /> : null}
      {children && <span>{children}</span>}
    </button>
  )
}

export function Segmented({ options, value, onChange, size, full }) {
  return (
    <div className={`segmented ${size === 'sm' ? 'segmented-sm' : ''} ${full ? 'segmented-full' : ''}`} role="radiogroup">
      {options.map((o) => {
        const v = typeof o === 'object' ? o.value : o
        const l = typeof o === 'object' ? o.label : o
        return (
          <button key={String(v)} role="radio" aria-checked={value === v} className={value === v ? 'on' : ''}
            onClick={() => onChange(v)} disabled={o.disabled} title={o.title}>
            {l}
          </button>
        )
      })}
    </div>
  )
}

export function Switch({ checked, onChange, label, disabled }) {
  return (
    <label className={`switch ${disabled ? 'disabled' : ''}`}>
      <input type="checkbox" checked={!!checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="switch-track"><span className="switch-thumb" /></span>
      {label && <span className="switch-label">{label}</span>}
    </label>
  )
}

export function InfoTip({ text, wide }) {
  if (!text) return null
  return (
    <span className={`infotip ${wide ? 'wide' : ''}`} tabIndex={0}>
      <Info size={13} />
      <span className="infotip-body">{text}</span>
    </span>
  )
}

/** Slider with numeric readout; `log` makes it move in log10 space. */
export function Slider({ label, value, min, max, step = 1, log, onChange, help, format, disabled, suffix, right }) {
  const toPos = (v) => (log ? Math.log10(v) : v)
  const fromPos = (p) => (log ? Number(Math.pow(10, p).toPrecision(3)) : p)
  const [local, setLocal] = useState(value)
  useEffect(() => setLocal(value), [value])
  const lo = toPos(min), hi = toPos(max)
  const pos = toPos(local ?? min)
  const pct = ((pos - lo) / (hi - lo)) * 100
  const display = format ? format(local) : log ? fmtSci(local) : local
  return (
    <div className={`slider ${disabled ? 'disabled' : ''}`}>
      <div className="slider-head">
        <span className="slider-label">{label}<InfoTip text={help} /></span>
        <span className="slider-value">{right}{display}{suffix}</span>
      </div>
      <input type="range" min={lo} max={hi} step={log ? (hi - lo) / 200 : step} value={pos} disabled={disabled}
        style={{ '--pct': `${pct}%` }}
        onChange={(e) => setLocal(fromPos(Number(e.target.value)))}
        onMouseUp={() => onChange(local)} onTouchEnd={() => onChange(local)}
        onKeyUp={() => onChange(local)} onBlur={() => local !== value && onChange(local)} />
      {log && (
        <div className="slider-ticks"><span>{fmtSci(min)}</span><span>{fmtSci(max)}</span></div>
      )}
    </div>
  )
}

export function Field({ label, help, children, inline }) {
  return (
    <div className={`field ${inline ? 'field-inline' : ''}`}>
      {label && <span className="field-label">{label}<InfoTip text={help} /></span>}
      {children}
    </div>
  )
}

export function NumberInput({ value, onChange, min, max, step = 'any', width = 90, placeholder }) {
  const [v, setV] = useState(value ?? '')
  useEffect(() => setV(value ?? ''), [value])
  const commit = () => {
    if (v === '' || v == null) return onChange(null)
    let n = Number(v)
    if (Number.isNaN(n)) return setV(value ?? '')
    if (min != null) n = Math.max(min, n)
    if (max != null) n = Math.min(max, n)
    onChange(n)
  }
  return (
    <input className="input num" style={{ width }} type="number" value={v} step={step} placeholder={placeholder}
      onChange={(e) => setV(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === 'Enter' && commit()} />
  )
}

export function Select({ value, onChange, options, width }) {
  return (
    <select className="input select" style={{ width }} value={value ?? ''} onChange={(e) => onChange(e.target.value)}>
      {options.map((o) => (
        <option key={o.value} value={o.value}>{o.label}</option>
      ))}
    </select>
  )
}

export function Callout({ kind = 'info', children, title, action }) {
  const Icon = { info: Info, warning: AlertTriangle, error: XCircle, success: CheckCircle2 }[kind]
  return (
    <div className={`callout callout-${kind}`}>
      <Icon size={16} />
      <div className="callout-text">
        {title && <strong>{title}</strong>}
        <div>{children}</div>
      </div>
      {action}
    </div>
  )
}

export function Spinner({ label }) {
  return (
    <div className="spinner-wrap"><Loader2 className="spin" size={20} />{label && <span>{label}</span>}</div>
  )
}

export function Tabs({ tabs, value, onChange }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.filter(Boolean).map((t) => (
        <button key={t.key} role="tab" aria-selected={value === t.key} className={value === t.key ? 'on' : ''}
          onClick={() => onChange(t.key)}>
          {t.icon && <t.icon size={14} />}{t.label}
          {t.badge != null && <span className="tab-badge">{t.badge}</span>}
        </button>
      ))}
    </div>
  )
}

export function Modal({ title, onClose, children, footer, width = 520 }) {
  const ref = useRef()
  useEffect(() => {
    const h = (e) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [onClose])
  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" style={{ width }} ref={ref} role="dialog" aria-modal="true">
        <header className="modal-head"><h3>{title}</h3><button className="icon-btn" onClick={onClose} aria-label="Close"><X size={18} /></button></header>
        <div className="modal-body">{children}</div>
        {footer && <footer className="modal-foot">{footer}</footer>}
      </div>
    </div>
  )
}

export function Empty({ icon: Icon, title, children, action }) {
  return (
    <div className="empty">
      {Icon && <div className="empty-icon"><Icon size={28} /></div>}
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action}
    </div>
  )
}

export function Sparkline({ values, color = '#666', width = 120, height = 30, strokeWidth = 1.4 }) {
  if (!values?.length) return null
  const n = values.length
  const pts = values.map((v, i) => `${((i / (n - 1)) * width).toFixed(1)},${(height - 2 - v * (height - 4)).toFixed(1)}`).join(' ')
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="sparkline" aria-hidden="true">
      <polyline points={pts} fill="none" stroke={color} strokeWidth={strokeWidth} strokeLinejoin="round" />
    </svg>
  )
}

export function useDebounced(fn, delay, deps) {
  const t = useRef()
  useEffect(() => {
    clearTimeout(t.current)
    t.current = setTimeout(fn, delay)
    return () => clearTimeout(t.current)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
}

/** Progressive disclosure: hides secondary settings behind a one-line toggle. */
export function More({ label, children, defaultOpen = false, count, className = '' }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className={`more ${open ? 'open' : ''} ${className}`}>
      <button type="button" className="more-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <ChevronRight size={14} className="more-chev" />
        <span className="more-label">{label}</span>
        {count != null && <span className="more-count">{count}</span>}
      </button>
      {open && <div className="more-body">{children}</div>}
    </div>
  )
}

/** Button that opens a small list of actions. */
export function Menu({ label, icon, items, variant, size, align = 'left', title }) {
  const [open, setOpen] = useState(false)
  const ref = useRef()
  useEffect(() => {
    if (!open) return
    const down = (e) => { if (!ref.current?.contains(e.target)) setOpen(false) }
    const key = (e) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', down)
    window.addEventListener('keydown', key)
    return () => { document.removeEventListener('mousedown', down); window.removeEventListener('keydown', key) }
  }, [open])
  return (
    <div className="menu" ref={ref}>
      <Button variant={variant} size={size} icon={icon} title={title} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        {label}<ChevronDown size={14} className="menu-caret" />
      </Button>
      {open && (
        <div className={`menu-pop menu-${align}`} role="menu">
          {items.filter(Boolean).map((it, i) => (it.divider ? <div key={i} className="menu-sep" /> : (
            <button key={i} type="button" role="menuitem" className="menu-item" disabled={it.disabled} title={it.title}
              onClick={() => { setOpen(false); it.onClick() }}>
              {it.icon && <it.icon size={15} />}
              <span><b>{it.label}</b>{it.desc && <small>{it.desc}</small>}</span>
            </button>
          )))}
        </div>
      )}
    </div>
  )
}

/** Radio list with a one-line explanation per option; the chosen option can reveal its own controls. */
export function ChoiceList({ options, value, onChange }) {
  return (
    <div className="choice-list" role="radiogroup">
      {options.map((o) => {
        const on = value === o.value
        return (
          <div key={o.value} className={`choice ${on ? 'on' : ''}`}>
            <button type="button" role="radio" aria-checked={on} className="choice-head" disabled={o.disabled} onClick={() => onChange(o.value)}>
              <span className="radio" />
              <span className="choice-text">
                <b>{o.label}{o.tag && <span className="choice-tag">{o.tag}</span>}</b>
                {o.desc && <small>{o.desc}</small>}
              </span>
            </button>
            {on && o.body && <div className="choice-body">{o.body}</div>}
          </div>
        )
      })}
    </div>
  )
}
