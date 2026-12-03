import { Canvas } from '@react-three/fiber'
import { useEffect, useMemo, useState } from 'react'
import { limitCloud, makeKidneyPhantom, parseGaussianJson, type Colormap, type GaussianCloud } from './gaussianCloud'
import { RunPanel } from './RunPanel'
import { Scene, type ClipAxis, type RenderMode, type SurfaceStyle } from './Viewer'

const PHANTOM_BUDGET = 20000

export function App() {
  const phantom = useMemo(() => makeKidneyPhantom(), [])
  const [source, setSource] = useState<GaussianCloud>(phantom)
  const [budget, setBudget] = useState(12000)
  const [mode, setMode] = useState<RenderMode>('splats')
  const [clipOn, setClipOn] = useState(true)
  const [axis, setAxis] = useState<ClipAxis>('x')
  const [offset, setOffset] = useState(0.05)
  const [flip, setFlip] = useState(false)
  const [opacity, setOpacity] = useState(0.85)
  const [scale, setScale] = useState(1)
  const [colormap, setColormap] = useState<Colormap>('ultrasound')
  const [rotate, setRotate] = useState(false)
  const [chrome, setChrome] = useState(true)
  const [resetToken, setResetToken] = useState(0)
  const [message, setMessage] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [showCloud, setShowCloud] = useState(true)
  const [surfaceStyle, setSurfaceStyle] = useState<SurfaceStyle>({})
  const [frameIndex, setFrameIndex] = useState(0)
  const [showFrame, setShowFrame] = useState(false)

  const cloud = useMemo(() => limitCloud(source, budget), [source, budget])
  const run = source.run
  const frames = run?.frames ?? []
  const frame = frames.length ? frames[Math.min(frameIndex, frames.length - 1)] : null

  useEffect(() => {
    const style: SurfaceStyle = {}
    for (const surface of source.run?.surfaces ?? []) {
      const errors = surface.key === 'false_positive' || surface.key === 'false_negative'
      style[surface.key] = { on: !errors, opacity: surface.key === 'expert' ? 0.45 : errors ? 0.8 : 0.6 }
    }
    setSurfaceStyle(style)
    const picks = source.run?.picks
    setFrameIndex(picks?.median ?? 0)
    setShowCloud(true)
    setShowFrame(false)
  }, [source])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target
      if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement) return
      if (event.key === 'h' || event.key === 'H') setChrome((value) => !value)
      if (event.key === 'c' || event.key === 'C') setClipOn((value) => !value)
      if (event.key === '[') setOffset((value) => Math.max(-1.15, value - 0.04))
      if (event.key === ']') setOffset((value) => Math.min(1.15, value + 0.04))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const loadFile = async (file: File) => {
    setMessage('Loading…')
    try {
      const parsed = parseGaussianJson(JSON.parse(await file.text()), file.name.replace(/\.json$/i, ''))
      setSource(parsed)
      setMessage(null)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not read that file')
    }
  }

  const shown =
    cloud.sourceCount > cloud.count
      ? `Showing ${cloud.count.toLocaleString()} of ${cloud.sourceCount.toLocaleString()} Gaussians`
      : `${cloud.count.toLocaleString()} Gaussians`

  return (
    <div
      className={`shell ${dragOver ? 'drag-over' : ''}`}
      onDragOver={(event) => {
        event.preventDefault()
        setDragOver(true)
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(event) => {
        event.preventDefault()
        setDragOver(false)
        const file = event.dataTransfer.files[0]
        if (file) void loadFile(file)
      }}
    >
      <Canvas
        camera={{ position: [2.55, 0.95, 2.45], fov: 38, near: 0.05, far: 40 }}
        dpr={[1, 1.75]}
        gl={{ antialias: true, alpha: false, powerPreference: 'high-performance', localClippingEnabled: true }}
        onCreated={({ gl }) => {
          gl.setClearColor('#07080c')
        }}
      >
        <Scene
          cloud={cloud}
          mode={mode}
          clip={{ enabled: clipOn, axis, offset, flip }}
          opacity={opacity}
          scale={scale}
          colormap={colormap}
          rotate={rotate}
          resetToken={resetToken}
          showCloud={showCloud}
          surfaceStyle={surfaceStyle}
          frame={showFrame ? frame : null}
        />
      </Canvas>

      {chrome ? (
        <>
          <header className="title">
            <p className="kicker">SonoVision</p>
            <h1>Gaussian splatting</h1>
            <p className="disclaimer">Educational use only. Not for diagnosis.</p>
          </header>
          <section className="panel" aria-label="Viewer controls">
            <div className="row spread">
              <strong>{source.name}</strong>
              <span className="muted">{shown}</span>
            </div>
            <div className="segment" role="group" aria-label="Representation">
              <button type="button" className={mode === 'splats' ? 'on' : ''} onClick={() => setMode('splats')}>
                Splats
              </button>
              <button
                type="button"
                className={mode === 'ellipsoids' ? 'on' : ''}
                onClick={() => setMode('ellipsoids')}
              >
                Ellipsoids
              </button>
            </div>
            <label className="check">
              <input type="checkbox" checked={clipOn} onChange={(event) => setClipOn(event.target.checked)} />
              Clip plane
            </label>
            <div className="segment" role="group" aria-label="Clip axis">
              {(['x', 'y', 'z'] as ClipAxis[]).map((item) => (
                <button key={item} type="button" className={axis === item ? 'on' : ''} onClick={() => setAxis(item)}>
                  {item.toUpperCase()}
                </button>
              ))}
            </div>
            <label className="slider">
              <span>Cut</span>
              <input
                type="range"
                min={-1.15}
                max={1.15}
                step={0.01}
                value={offset}
                disabled={!clipOn}
                onChange={(event) => setOffset(Number(event.target.value))}
              />
            </label>
            <label className="check">
              <input type="checkbox" checked={flip} disabled={!clipOn} onChange={(event) => setFlip(event.target.checked)} />
              Keep the other side
            </label>
            <label className="slider">
              <span>Opacity</span>
              <input
                type="range"
                min={0.15}
                max={1.4}
                step={0.01}
                value={opacity}
                onChange={(event) => setOpacity(Number(event.target.value))}
              />
            </label>
            <label className="slider">
              <span>Size</span>
              <input
                type="range"
                min={0.4}
                max={2.2}
                step={0.01}
                value={scale}
                onChange={(event) => setScale(Number(event.target.value))}
              />
            </label>
            <div className="segment" role="group" aria-label="Colour">
              <button
                type="button"
                className={colormap === 'ultrasound' ? 'on' : ''}
                onClick={() => setColormap('ultrasound')}
              >
                Ultrasound
              </button>
              <button
                type="button"
                className={colormap === 'structure' ? 'on' : ''}
                onClick={() => setColormap('structure')}
              >
                Structure
              </button>
            </div>
            {run?.surfaces.length ? (
              <div className="group">
                <p className="group-title">Segmentation</p>
                <label className="check">
                  <input type="checkbox" checked={showCloud} onChange={(event) => setShowCloud(event.target.checked)} />
                  Reconstruction
                </label>
                {run.surfaces.map((surface) => {
                  const style = surfaceStyle[surface.key] ?? { on: false, opacity: 0.6 }
                  const update = (next: Partial<typeof style>) =>
                    setSurfaceStyle((current) => ({ ...current, [surface.key]: { ...style, ...next } }))
                  return (
                    <div className="layer" key={surface.key}>
                      <label className="check">
                        <input type="checkbox" checked={style.on} onChange={(event) => update({ on: event.target.checked })} />
                        <i className="swatch" style={{ background: surface.color }} />
                        {surface.name}
                      </label>
                      <input
                        type="range"
                        min={0.1}
                        max={1}
                        step={0.01}
                        value={style.opacity}
                        disabled={!style.on}
                        aria-label={`${surface.name} opacity`}
                        onChange={(event) => update({ opacity: Number(event.target.value) })}
                      />
                    </div>
                  )
                })}
              </div>
            ) : null}
            {frames.length ? (
              <label className="check">
                <input type="checkbox" checked={showFrame} onChange={(event) => setShowFrame(event.target.checked)} />
                Withheld frame in 3D
              </label>
            ) : null}
            {source.sourceCount > PHANTOM_BUDGET ? (
              <label className="slider">
                <span>Detail</span>
                <input
                  type="range"
                  min={4000}
                  max={Math.min(source.sourceCount, 40000)}
                  step={1000}
                  value={Math.min(budget, source.sourceCount)}
                  onChange={(event) => setBudget(Number(event.target.value))}
                />
              </label>
            ) : null}
            <div className="actions">
              <label className="file">
                Load JSON
                <input
                  type="file"
                  accept="application/json,.json"
                  onChange={(event) => {
                    const file = event.target.files?.[0]
                    if (file) void loadFile(file)
                    event.target.value = ''
                  }}
                />
              </label>
              <button type="button" onClick={() => setRotate((value) => !value)}>
                {rotate ? 'Stop rotation' : 'Rotate'}
              </button>
              <button type="button" onClick={() => setResetToken((value) => value + 1)}>
                Reset view
              </button>
              {source.id !== phantom.id ? (
                <button
                  type="button"
                  onClick={() => {
                    setSource(phantom)
                    setMessage(null)
                  }}
                >
                  Phantom
                </button>
              ) : null}
            </div>
            {message ? <p className="error">{message}</p> : null}
          </section>
          {run ? <RunPanel run={run} frameIndex={Math.min(frameIndex, Math.max(frames.length - 1, 0))} onFrame={setFrameIndex} /> : null}
        </>
      ) : (
        <button type="button" className="show-chrome" onClick={() => setChrome(true)}>
          Show controls
        </button>
      )}
    </div>
  )
}
