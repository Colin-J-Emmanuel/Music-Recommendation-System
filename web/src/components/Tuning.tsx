import { DEFAULTS, type Options } from '../engine/recommend'

interface Props {
  options: Options
  onChange: (options: Options) => void
}

export function Tuning({ options, onChange }: Props) {
  const nudge = (key: keyof Options['nudge'], value: number) =>
    onChange({ ...options, nudge: { ...options.nudge, [key]: value } })
  return (
    <section className="tuning" aria-labelledby="tuning-title">
      <div className="tuning-head">
        <h2 id="tuning-title">Steer it</h2>
        {JSON.stringify(options) !== JSON.stringify(DEFAULTS) && (
          <button type="button" className="text" onClick={() => onChange(DEFAULTS)}>Reset</button>
        )}
      </div>
      <Slider name="Match on" low="Sound" high="Genre" min={0} max={1} step={0.1} value={options.sceneWeight}
        onChange={(sceneWeight) => onChange({ ...options, sceneWeight })} />
      <Slider name="Energy" low="Calmer" high="Livelier" min={-2} max={2} step={0.5} value={options.nudge.energy}
        onChange={(v) => nudge('energy', v)} />
      <Slider name="Mood" low="Sadder" high="Happier" min={-2} max={2} step={0.5} value={options.nudge.valence}
        onChange={(v) => nudge('valence', v)} />
      <Slider name="Tempo" low="Slower" high="Faster" min={-2} max={2} step={0.5} value={options.nudge.tempo}
        onChange={(v) => nudge('tempo', v)} />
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
  const middle = (min + max) / 2
  const reach = Math.round((Math.abs(value - middle) / (max - middle)) * 100)
  const text = reach === 0 ? 'Balanced' : `${value < middle ? low : high}, ${reach}%`
  return (
    <label className="slider">
      <span className="low">{low}</span>
      <input type="range" aria-label={name} aria-valuetext={text} min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))} />
      <span className="high">{high}</span>
    </label>
  )
}
