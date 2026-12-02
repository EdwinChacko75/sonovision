import { Canvas } from '@react-three/fiber'
import { useEffect, useMemo, useState } from 'react'
import { limitCloud, makeKidneyPhantom, parseGaussianJson, type Colormap, type GaussianCloud } from './gaussianCloud'
import { Scene, type ClipAxis, type RenderMode } from './Viewer'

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

  const cloud = useMemo(() => limitCloud(source, budget), [source, budget])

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
    setMessage('Reading file…')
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
        />
      </Canvas>

      {chrome ? (
        <>
          <header className="title">
            <p className="kicker">SonoVision</p>
            <h1>Gaussian splatting</h1>
            <p className="disclaimer">Educational research prototype. Not for diagnosis.</p>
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
            <p className="hint">{source.note}</p>
            {message ? <p className="error">{message}</p> : null}
            <p className="hint">Drag to orbit, scroll to zoom. H hides these controls. C toggles the clip. [ and ] move the cut.</p>
          </section>
        </>
      ) : (
        <button type="button" className="show-chrome" onClick={() => setChrome(true)}>
          Show controls
        </button>
      )}
    </div>
  )
}
