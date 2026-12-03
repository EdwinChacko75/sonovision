import type { RunLayers } from './gaussianCloud'

function fmt(value: number | null, digits: number): string {
  return value === null ? '–' : value.toFixed(digits)
}

export function RunPanel({
  run,
  frameIndex,
  onFrame,
}: {
  run: RunLayers
  frameIndex: number
  onFrame: (index: number) => void
}) {
  const frame = run.frames[frameIndex]
  const picks = run.picks
  return (
    <section className="panel side" aria-label="Run details">
      <div className="row spread">
        <strong>{run.subject || 'Run'}</strong>
        <span className="muted">
          {run.method}
          {run.segmenter ? ` + ${run.segmenter}` : ''}
        </span>
      </div>
      {run.notice ? <p className="hint">{run.notice}</p> : null}

      {frame ? (
        <div className="group">
          <p className="group-title">Withheld frames</p>
          <div className="triptych">
            {(
              [
                ['Measured', frame.measured],
                ['Reconstructed', frame.reconstructed],
                ['Error', frame.error],
              ] as const
            ).map(([label, src]) => (
              <figure key={label}>
                {src ? <img src={src} alt={`${label}, frame ${frame.id}`} /> : <div className="empty" />}
                <figcaption>{label}</figcaption>
              </figure>
            ))}
          </div>
          <label className="slider">
            <span>Frame</span>
            <input
              type="range"
              min={0}
              max={run.frames.length - 1}
              step={1}
              value={frameIndex}
              onChange={(event) => onFrame(Number(event.target.value))}
            />
          </label>
          {picks ? (
            <div className="segment" role="group" aria-label="Jump to frame">
              {(['worst', 'median', 'best'] as const).map((key) =>
                picks[key] !== undefined ? (
                  <button
                    key={key}
                    type="button"
                    className={picks[key] === frameIndex ? 'on' : ''}
                    onClick={() => onFrame(picks[key] as number)}
                  >
                    {key[0].toUpperCase() + key.slice(1)}
                  </button>
                ) : null,
              )}
            </div>
          ) : null}
          <dl className="stats">
            <div>
              <dt>Frame</dt>
              <dd>{frame.id}</dd>
            </div>
            <div>
              <dt>PSNR</dt>
              <dd>{fmt(frame.psnr, 2)} dB</dd>
            </div>
            <div>
              <dt>SSIM</dt>
              <dd>{fmt(frame.ssim, 3)}</dd>
            </div>
            <div>
              <dt>Dice</dt>
              <dd>{fmt(frame.dice, 3)}</dd>
            </div>
          </dl>
          <p className="legend">
            <i className="swatch" style={{ background: '#32cd32' }} /> Expert
            <i className="swatch" style={{ background: '#ff6347' }} /> Predicted
          </p>
        </div>
      ) : null}

      {run.scores.length ? (
        <div className="group">
          <p className="group-title">Scores</p>
          <table className="scores">
            <tbody>
              {run.scores.map((row) => (
                <tr key={row.label}>
                  <td>{row.label}</td>
                  <td>{row.value}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      {run.citation.length ? <p className="cite">Data: {run.citation.join('; ')}</p> : null}
    </section>
  )
}
