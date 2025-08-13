export default function ResultCard({ result }) {
  const { id, disease, confidence, description, measures, image_url, model_info } = result
  return (
    <div className="card p-6">
      <div className="flex flex-col md:flex-row gap-6">
        <img src={image_url} alt="uploaded" className="w-full md:w-64 rounded-lg border" />
        <div className="flex-1">
          <div className="flex items-center justify-between">
            <h3 className="text-xl font-semibold">Prediction</h3>
            <a className="btn btn-secondary" href={`/api/report/${id}`} target="_blank" rel="noreferrer">Download PDF</a>
          </div>
          <div className="mt-3">
            <div className="text-sm text-muted">Disease</div>
            <div className="text-lg font-medium capitalize">{disease}</div>
          </div>
          <div className="mt-3">
            <div className="text-sm text-muted">Confidence</div>
            <div className="text-lg font-medium">{confidence}%</div>
          </div>
          <div className="mt-4">
            <div className="text-sm text-muted mb-1">Description</div>
            <p className="leading-relaxed">{description}</p>
          </div>
          <div className="mt-4">
            <div className="text-sm text-muted mb-1">Preventive Measures / Treatments</div>
            <ul className="list-disc ml-5 space-y-1">
              {measures?.map((m, idx) => (
                <li key={idx}>{m}</li>
              ))}
            </ul>
          </div>
          {model_info && (
            <div className="mt-4 p-3 bg-blue-50 rounded-lg border border-blue-200">
              <div className="text-sm text-blue-800 font-medium">Model Information</div>
              <div className="text-sm text-blue-700">{model_info}</div>
            </div>
          )}
        </div>
      </div>
    </div>
  )} 