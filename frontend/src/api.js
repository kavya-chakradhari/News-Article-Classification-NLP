const DEFAULT_BACKEND_URL = 'https://news-article-classification-nlp-5svw.onrender.com'
const API_BASE = (
  import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.PROD ? DEFAULT_BACKEND_URL : '')
).replace(/\/+$/, '')

async function parseErrorResponse(response) {
  try {
    const data = await response.json()
    if (data && typeof data.detail === 'string') {
      return data.detail
    }
  } catch {
    // Ignore JSON parse errors on non-JSON error responses
  }
  return `Request failed with status ${response.status}`
}

export async function fetchHealth() {
  const response = await fetch(`${API_BASE}/api/health`)
  if (!response.ok) {
    throw new Error(await parseErrorResponse(response))
  }
  return response.json()
}

export async function predictText({ text }) {
  const response = await fetch(`${API_BASE}/api/predict/text`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text: text || '',
    }),
  })
  if (!response.ok) {
    throw new Error(await parseErrorResponse(response))
  }
  return response.json()
}

export async function predictFile({ file }) {
  const formData = new FormData()
  formData.append('file', file)

  const response = await fetch(`${API_BASE}/api/predict/file`, {
    method: 'POST',
    body: formData,
  })
  if (!response.ok) {
    throw new Error(await parseErrorResponse(response))
  }
  return response.json()
}
