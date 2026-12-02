import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { IconCheck, IconChevron } from "./icons";
import { useDismiss } from "./useDismiss";

export interface SelectOption<T extends string = string> {
  value: T;
  label: string;
  hint?: string;
}

/** Custom accessible studio dropdown replacing native browser <select>. */
export function Select<T extends string = string>({
  id,
  value,
  options,
  onChange,
  placeholder = "Selecionar…",
  disabled,
}: {
  id?: string;
  value: T;
  options: readonly SelectOption<T>[];
  onChange: (v: T) => void;
  placeholder?: string;
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [focusIdx, setFocusIdx] = useState(-1);
  const wrapRef = useRef<HTMLDivElement>(null);
  const listId = useId();
  useDismiss(wrapRef, open, () => setOpen(false));

  const current = options.find((o) => o.value === value);
  const curIdx = Math.max(0, options.findIndex((o) => o.value === value));

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (disabled) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) {
        setOpen(true);
        setFocusIdx(curIdx);
        return;
      }
      const delta = e.key === "ArrowDown" ? 1 : -1;
      setFocusIdx((i) => (i + delta + options.length) % options.length);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (!open) {
        setOpen(true);
        setFocusIdx(curIdx);
      } else if (focusIdx >= 0 && options[focusIdx]) {
        onChange(options[focusIdx].value);
        setOpen(false);
      }
    } else if (e.key === "Escape" && open) {
      e.stopPropagation();
      setOpen(false);
    }
  };

  return (
    <div className="cselect" ref={wrapRef}>
      <button
        type="button"
        id={id}
        className={`input cselect-btn${open ? " open" : ""}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        disabled={disabled}
        onClick={() => {
          setFocusIdx(curIdx);
          setOpen((o) => !o);
        }}
        onKeyDown={onKeyDown}
      >
        <span className={current ? "" : "muted"}>{current?.label ?? placeholder}</span>
        <IconChevron size={13} />
      </button>
      {open && (
        <div id={listId} role="listbox" className="menu cselect-pop">
          {options.map((o, i) => {
            const sel = o.value === value;
            return (
              <button
                type="button"
                role="option"
                key={o.value}
                aria-selected={sel}
                className={`cselect-opt${i === focusIdx ? " hi" : ""}`}
                onClick={() => {
                  onChange(o.value);
                  setOpen(false);
                }}
              >
                <span className="cselect-mark">{sel && <IconCheck size={12} />}</span>
                <span className="cselect-lbl">
                  <b>{o.label}</b>
                  {o.hint && <small>{o.hint}</small>}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

/** Custom editable combobox with floating filtered options (replaces native HTML <datalist>). */
export function ComboInput({
  id,
  value,
  placeholder,
  options,
  onChange,
}: {
  id?: string;
  value: string;
  placeholder?: string;
  options?: string[];
  onChange: (v: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);
  useDismiss(wrapRef, open, () => setOpen(false));

  const q = value.trim().toLowerCase();
  const list = options ?? [];
  const filtered = q ? list.filter((m) => m.toLowerCase().includes(q)) : list;
  const shown = (filtered.length ? filtered : list).slice(0, 40);

  return (
    <div className="combo" ref={wrapRef}>
      <div className="combo-row">
        <input
          id={id}
          className="input"
          placeholder={placeholder}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onFocus={() => list.length > 0 && setOpen(true)}
        />
        {list.length > 0 && (
          <button
            type="button"
            className="combo-btn"
            aria-label="Escolher modelo da lista"
            aria-expanded={open}
            onClick={() => setOpen((o) => !o)}
          >
            <IconChevron size={13} />
          </button>
        )}
      </div>
      {open && shown.length > 0 && (
        <div className="menu combo-pop" role="listbox">
          {shown.map((m) => (
            <button
              type="button"
              role="option"
              key={m}
              aria-selected={m === value}
              className="cselect-opt"
              onClick={() => {
                onChange(m);
                setOpen(false);
              }}
            >
              <span className="cselect-mark">{m === value && <IconCheck size={12} />}</span>
              <span className="cselect-lbl"><b className="mono">{m}</b></span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

/** Custom studio timeline scrubber (replaces raw <input type="range">). */
export function Scrubber({
  valueRef,
  maxRef,
  onScrubStart,
  onScrub,
  onScrubEnd,
  ariaLabel,
}: {
  valueRef: React.MutableRefObject<HTMLDivElement | null>;
  maxRef: React.MutableRefObject<number>;
  onScrubStart: () => void;
  onScrub: (nextTime: number) => void;
  onScrubEnd: () => void;
  ariaLabel: string;
}) {
  const trackRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const seekFromEvent = (clientX: number) => {
    const el = trackRef.current;
    if (!el || maxRef.current <= 0) return;
    const rect = el.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    onScrub(frac * maxRef.current);
  };

  useEffect(() => {
    const move = (e: PointerEvent) => dragging.current && seekFromEvent(e.clientX);
    const up = () => {
      if (!dragging.current) return;
      dragging.current = false;
      onScrubEnd();
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
  });

  return (
    <div
      ref={(el) => {
        trackRef.current = el;
        valueRef.current = el;
      }}
      className="scrubber"
      role="slider"
      tabIndex={0}
      aria-label={ariaLabel}
      aria-valuemin={0}
      aria-valuemax={maxRef.current || 1}
      aria-valuenow={0}
      onPointerDown={(e) => {
        e.preventDefault();
        dragging.current = true;
        onScrubStart();
        seekFromEvent(e.clientX);
      }}
      onKeyDown={(e) => {
        const cur = Number(trackRef.current?.getAttribute("aria-valuenow") ?? 0);
        const step = Math.max(0.033, maxRef.current / 30);
        if (e.key === "ArrowLeft") {
          e.preventDefault();
          onScrub(Math.max(0, cur - step));
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          onScrub(Math.min(maxRef.current, cur + step));
        } else if (e.key === "Home") {
          e.preventDefault();
          onScrub(0);
        } else if (e.key === "End") {
          e.preventDefault();
          onScrub(maxRef.current);
        }
      }}
    >
      <div className="scrubber-rail">
        <div className="scrubber-fill" />
        <div className="scrubber-thumb" />
      </div>
    </div>
  );
}

/** Custom collapsible section replacing raw HTML <details><summary>. */
export function Disclosure({
  label,
  defaultOpen = false,
  children,
}: {
  label: string;
  defaultOpen?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={`disc${open ? " open" : ""}`}>
      <button type="button" className="disc-btn" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        <IconChevron size={12} />
        <span>{label}</span>
      </button>
      {open && <div className="disc-body">{children}</div>}
    </div>
  );
}
