import type { CSSProperties } from 'react'
import { DEFAULTS, type Options } from '../engine/recommend'

interface Props {
  options: Options
  onChange: (options: Options) => void
}

export function Tuning({ options, onChange }: Props) {
  const nudge = (key: keyof Options['nudge']) => (value: number) =>
    onChange({ ...options, nudge: { ...options.nudge, [key]: value } })
  const changed = JSON.stringify(options) !== JSON.stringify(DEFAULTS)
  return (
    <section className="tuning surface" aria-label="Steer the matches">
      <Slider name="Match on" low="Sound" high="Genre" min={0} max={1} step={0.1} value={options.sceneWeight}
        onChange={(sceneWeight) => onChange({ ...options, sceneWeight })} />
      <Slider name="Energy" low="Calmer" high="Livelier" min={-2} max={2} step={0.5} value={options.nudge.energy} onChange={nudge('energy')} />
      <Slider name="Mood" low="Sadder" high="Happier" min={-2} max={2} step={0.5} value={options.nudge.valence} onChange={nudge('valence')} />
      <Slider name="Tempo" low="Slower" high="Faster" min={-2} max={2} step={0.5} value={options.nudge.tempo} onChange={nudge('tempo')} />
      <button type="button" className="quiet" disabled={!changed} onClick={() => onChange(DEFAULTS)}>Reset</button>
    </section>
  )
}

interface SliderProps {
  name: string
  low: string
  high: string
  min: number
  max: number
  step: number
  value: number
  onChange: (value: number) => void
}

function Slider({ name, low, high, min, max, step, value, onChange }: SliderProps) {
  const at = (value - min) / (max - min)
  const reach = Math.round(Math.abs(at - 0.5) * 200)
  const text = reach === 0 ? 'Balanced' : `${at < 0.5 ? low : high}, ${reach}%`
  // The coloured part of the track grows out from the middle.
  const fill = { '--from': Math.min(at, 0.5), '--to': Math.max(at, 0.5) } as CSSProperties
  return (
    <label className="slider">
      <input type="range" aria-label={name} aria-valuetext={text} min={min} max={max} step={step} value={value} style={fill}
        onChange={(e) => onChange(Number(e.target.value))} />
      <span className={at < 0.5 ? 'on' : undefined}>{low}</span>
      <span className={at > 0.5 ? 'on' : undefined}>{high}</span>
    </label>
  )
}
