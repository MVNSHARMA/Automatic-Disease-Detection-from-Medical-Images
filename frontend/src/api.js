import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '',
})

export const uploadImage = async (file) => {
  const form = new FormData()
  form.append('file', file)
  const { data } = await api.post('/api/predict', form, {
    headers: { 'Content-Type': 'multipart/form-data' }
  })
  return data
}

export const fetchHistory = async () => {
  const { data } = await api.get('/api/history')
  return data
}

export const getReportUrl = (id) => `${api.defaults.baseURL}/api/report/${id}` || `/api/report/${id}`

export default api 