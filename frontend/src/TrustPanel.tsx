
export type TrustResponse = {
  verdict: string
  label: string
  reasons: string[]
  signals: {
    quality_score: number | null
    calibrated_confidence: number | null
    uncertainty: number | null
    ood_score: number | null
    ood_flag: boolean | null
  }
  artifacts: Record<string, boolean>
  disclaimer: string
}

export default function TrustPanel({
  data,
  loading
}: {
  data: TrustResponse | null
  loading: boolean
}) {
  return (
    <div className="card">
      <h2>Trust Signals &amp; Reliability</h2>

      {loading && <p>Calculating trust signals...</p>}

      {!loading && !data && (
        <p>Upload an image to view trust signals.</p>
      )}

      {data && (
        <>
          <h3>{data.label}</h3>

          <div className="row">
            <span>Verdict</span>
            <span>{data.verdict}</span>
          </div>

          <div className="row">
            <span>Image quality</span>
            <span>
              {data.signals.quality_score === null
                ? 'Unavailable'
                : `${data.signals.quality_score}/100`}
            </span>
          </div>

          <div className="row">
            <span>Calibrated confidence</span>
            <span>
              {data.signals.calibrated_confidence === null
                ? 'Unavailable'
                : `${(data.signals.calibrated_confidence * 100).toFixed(1)}%`}
            </span>
          </div>

          <div className="row">
            <span>Normalized entropy uncertainty</span>
            <span>
              {data.signals.uncertainty === null
                ? 'Unavailable'
                : data.signals.uncertainty.toFixed(4)}
            </span>
          </div>

          <div className="row">
            <span>OOD score</span>
            <span>
              {data.signals.ood_score === null
                ? 'Unavailable'
                : data.signals.ood_score.toFixed(4)}
            </span>
          </div>

          <div className="row">
            <span>OOD flag</span>
            <span>
              {data.signals.ood_flag === null
                ? 'Unavailable'
                : data.signals.ood_flag
                  ? 'Flagged'
                  : 'Not flagged'}
            </span>
          </div>

          <h3>Artifact availability</h3>

          {Object.entries(data.artifacts).map(([name, available]) => (
            <div className="row" key={name}>
              <span>{name}</span>
              <span>{available ? 'Available' : 'Unavailable'}</span>
            </div>
          ))}

          <h3>Reasons</h3>

          <ul>
            {data.reasons.map((reason, index) => (
              <li key={index}>{reason}</li>
            ))}
          </ul>

          <p>{data.disclaimer}</p>
        </>
      )}
    </div>
  )
}
