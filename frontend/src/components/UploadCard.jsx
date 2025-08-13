import { useCallback, useState } from 'react'
import { uploadImage, getReportUrl } from '../api'
import LoadingSpinner from './LoadingSpinner'
import ResultCard from './ResultCard'

export default function UploadCard() {
  const [dragOver, setDragOver] = useState(false)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')

  const onSelect = useCallback((f) => {
    setError('')
    if (!f) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
  }, [])

  const onDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files?.[0]
    if (f) onSelect(f)
  }

  const onUpload = async () => {
    if (!file) return
    try {
      setLoading(true)
      const res = await uploadImage(file)
      setResult(res)
    } catch (err) {
      setError(err?.response?.data?.detail || 'Upload failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="card card-hover p-6">
      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        className={`border-2 border-dashed rounded-xl p-8 text-center ${dragOver ? 'border-primary bg-sky-50' : 'border-slate-300'}`}
      >
        <p className="text-sm text-muted mb-2">Drag & drop a medical image (JPG/PNG/BMP), or</p>
        <label className="btn btn-secondary cursor-pointer">
          <input type="file" accept="image/*" className="hidden" onChange={(e) => onSelect(e.target.files?.[0])} />
          Choose File
        </label>
        {preview && (
          <div className="mt-4 flex flex-col items-center gap-3">
            <img src={preview} alt="preview" className="max-h-64 rounded-lg border" />
            <button className="btn btn-primary" onClick={onUpload} disabled={loading}>
              {loading ? 'Analyzing…' : 'Analyze Image'}
            </button>
          </div>
        )}
      </div>

      {loading && (
        <div className="mt-6"><LoadingSpinner /></div>
      )}

      {error && (
        <div className="mt-4 text-red-600 text-sm">{error}</div>
      )}

      {result && (
        <div className="mt-6">
          <ResultCard result={result} />
        </div>
      )}
    </div>
  )
} 