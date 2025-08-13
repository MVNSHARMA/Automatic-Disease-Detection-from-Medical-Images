import { useEffect, useState } from 'react'
import { fetchHistory } from '../api'

export default function History() {
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    const load = async () => {
      try {
        const data = await fetchHistory()
        setItems(data)
      } catch (e) {
        setError('Failed to load history')
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [])

  if (loading) return <div className="text-muted">Loading history…</div>
  if (error) return <div className="text-red-600">{error}</div>
  if (!items?.length) return <div className="text-muted">No analyses yet in this session.</div>

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
      {items.map(item => (
        <div key={item.id} className="card p-4">
          <img src={item.image_url} alt="preview" className="w-full h-40 object-cover rounded border" />
          <div className="mt-3 flex items-center justify-between">
            <div>
              <div className="text-xs text-muted">Disease</div>
              <div className="font-medium capitalize">{item.disease}</div>
            </div>
            <div className="tag">{item.confidence}%</div>
          </div>
          <div className="mt-2 text-xs text-muted">{new Date(item.timestamp).toLocaleString()}</div>
          <a className="btn btn-secondary mt-3" href={`/api/report/${item.id}`} target="_blank" rel="noreferrer">Download PDF</a>
        </div>
      ))}
    </div>
  )
} 