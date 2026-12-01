import { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  File,
  FileText,
  Hash,
  History,
  Loader2,
  Newspaper,
  Sparkles,
  Trash2,
  Type,
  Upload,
  X,
} from 'lucide-react'
import { fetchHealth, predictFile, predictText } from './api'

const SAMPLE_ARTICLES = [
  {
    label: 'Sports',
    text: 'Rain brought an early end to the fifth and final day of the second Test between New Zealand and India at Hagley Oval on Tuesday, forcing the contest to finish in a draw and leaving the two-match series locked at 0-0. India were 150/1 in their second innings when persistent showers halted play.',
  },
  {
    label: 'Business',
    text: 'Global stock indexes rallied Tuesday as the central bank signaled a pause in interest rate hikes amid cooling inflation. Major technology and banking firms also reported quarterly corporate earnings that beat Wall Street analyst forecasts.',
  },
  {
    label: 'Food & Drink',
    text: 'Combine roasted garlic, fresh lemon juice, extra-virgin olive oil, basil, and parmesan cheese with al dente spaghetti for an effortless 20-minute weeknight dinner recipe that tastes restaurant-quality.',
  },
  {
    label: 'Politics',
    text: 'Lawmakers voted late Thursday to pass a bipartisan infrastructure and clean energy funding bill aimed at modernizing regional transit networks and upgrading national power grids across the country.',
  },
  {
    label: 'Wellness',
    text: 'New clinical research highlights how maintaining a consistent sleep schedule, practicing mindfulness meditation, and taking a 30-minute morning walk can significantly lower daily stress and cortisol levels.',
  },
]

function formatBytes(bytes) {
  if (!bytes) return '0 B'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export default function App() {
  const [health, setHealth] = useState(null)
  const [healthError, setHealthError] = useState('')

  const [mode, setMode] = useState('text') // 'text' | 'file'
  const [articleText, setArticleText] = useState('')
  const [selectedFile, setSelectedFile] = useState(null)
  const [isDragging, setIsDragging] = useState(false)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [showAllScores, setShowAllScores] = useState(false)
  const [copiedHeadline, setCopiedHeadline] = useState(false)
  const [history, setHistory] = useState([])

  const fileInputRef = useRef(null)

  useEffect(() => {
    let active = true
    fetchHealth()
      .then((data) => {
        if (!active) return
        setHealth(data)
        setHealthError('')
      })
      .catch((err) => {
        if (!active) return
        setHealthError(err.message || 'Backend API unreachable')
      })
    return () => {
      active = false
    }
  }, [])

  const pushHistory = (entryResult, title) => {
    setHistory((prev) => [
      {
        id: Date.now(),
        title,
        result: entryResult,
      },
      ...prev.slice(0, 7),
    ])
  }

  const handleTextSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setLoading(true)
    setCopiedHeadline(false)
    try {
      const data = await predictText({ text: articleText })
      setResult(data)
      setShowAllScores(false)
      pushHistory(data, data.predicted_headline || data.document.preview)
    } catch (err) {
      setError(err.message || 'Failed to classify text.')
    } finally {
      setLoading(false)
    }
  }

  const handleFileSubmit = async (e) => {
    e.preventDefault()
    if (!selectedFile) return
    setError('')
    setLoading(true)
    setCopiedHeadline(false)
    try {
      const data = await predictFile({ file: selectedFile })
      setResult(data)
      setShowAllScores(false)
      pushHistory(data, `${selectedFile.name} — ${data.predicted_headline}`)
    } catch (err) {
      setError(err.message || 'Failed to process uploaded document.')
    } finally {
      setLoading(false)
    }
  }

  const handleFileSelection = (file) => {
    if (!file) return
    setError('')
    setSelectedFile(file)
  }

  const handleCopyHeadline = async () => {
    if (!result?.predicted_headline) return
    try {
      await navigator.clipboard.writeText(result.predicted_headline)
      setCopiedHeadline(true)
      setTimeout(() => setCopiedHeadline(false), 1800)
    } catch {
      // Ignore clipboard failures in restricted environments
    }
  }

  const visibleScores = result
    ? showAllScores
      ? result.scores
      : result.scores.slice(0, 5)
    : []

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Newspaper size={22} />
          </div>
          <div>
            <h1>NewsScope AI Classifier</h1>
            <p>Provide news context, Word (.docx), or PDF documents to predict category &amp; headline</p>
          </div>
        </div>

        <div className="topbar-controls">
          <div className={`status-pill ${health?.status === 'ok' ? 'online' : 'offline'}`}>
            <span className="status-dot" />
            {health?.status === 'ok'
              ? `Pipeline Ready · ${health.categories?.length || 10} Categories`
              : healthError || 'Connecting to API...'}
          </div>
        </div>
      </header>

      <main className="workspace-grid">
        {/* Left: Input Card */}
        <section className="card">
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'text'}
              className={`tab-btn ${mode === 'text' ? 'active' : ''}`}
              onClick={() => {
                setMode('text')
                setError('')
              }}
            >
              <Type size={16} />
              Text Input
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'file'}
              className={`tab-btn ${mode === 'file' ? 'active' : ''}`}
              onClick={() => {
                setMode('file')
                setError('')
              }}
            >
              <Upload size={16} />
              Upload Document (PDF / DOCX)
            </button>
          </div>

          {error && (
            <div className="alert-error" role="alert">
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>{error}</span>
            </div>
          )}

          {mode === 'text' ? (
            <form onSubmit={handleTextSubmit}>
              <div className="field-group">
                <label className="field-label" htmlFor="body-input">
                  <span>News Context / Article Content</span>
                  <span className="field-hint">{articleText.length} chars</span>
                </label>
                <textarea
                  id="body-input"
                  className="text-area"
                  style={{ minHeight: 230 }}
                  placeholder="Paste the news article context or story text here to predict its headline and category..."
                  value={articleText}
                  onChange={(e) => setArticleText(e.target.value)}
                />
              </div>

              <div className="samples-row">
                <span className="samples-label">Try sample:</span>
                {SAMPLE_ARTICLES.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    className="sample-chip"
                    onClick={() => {
                      setArticleText(sample.text)
                      setError('')
                    }}
                  >
                    {sample.label}
                  </button>
                ))}
              </div>

              <div className="actions-row">
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={loading || !articleText.trim()}
                >
                  {loading ? (
                    <>
                      <Loader2 size={17} className="spin" />
                      Analyzing Context...
                    </>
                  ) : (
                    <>
                      <Sparkles size={17} />
                      Predict Category &amp; Headline
                    </>
                  )}
                </button>
                {articleText && (
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => {
                      setArticleText('')
                      setError('')
                    }}
                  >
                    <Trash2 size={15} />
                    Clear
                  </button>
                )}
              </div>
            </form>
          ) : (
            <form onSubmit={handleFileSubmit}>
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.docx,.txt,.md"
                style={{ display: 'none' }}
                onChange={(e) => handleFileSelection(e.target.files?.[0])}
              />

              <div
                className={`dropzone ${isDragging ? 'dragging' : ''}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault()
                  setIsDragging(true)
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setIsDragging(false)
                  handleFileSelection(e.dataTransfer.files?.[0])
                }}
              >
                <div className="dropzone-icon">
                  <FileText size={24} />
                </div>
                <h3>Drop your document here or click to browse</h3>
                <p>Supports .pdf, .docx, .txt, and .md files up to {health?.max_file_size_mb || 10} MB</p>
              </div>

              {selectedFile && (
                <div className="file-pill">
                  <div className="file-pill-info">
                    <File size={18} color="#2563eb" />
                    <div style={{ minWidth: 0 }}>
                      <div className="file-pill-name">{selectedFile.name}</div>
                      <div className="file-pill-meta">{formatBytes(selectedFile.size)}</div>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="icon-btn"
                    aria-label="Remove selected file"
                    onClick={() => {
                      setSelectedFile(null)
                      if (fileInputRef.current) fileInputRef.current.value = ''
                    }}
                  >
                    <X size={16} />
                  </button>
                </div>
              )}

              <button
                type="submit"
                className="btn-primary"
                style={{ width: '100%' }}
                disabled={loading || !selectedFile}
              >
                {loading ? (
                  <>
                    <Loader2 size={17} className="spin" />
                    Extracting &amp; Analyzing...
                  </>
                ) : (
                  <>
                    <Sparkles size={17} />
                    Extract, Predict Category &amp; Headline
                  </>
                )}
              </button>
            </form>
          )}
        </section>

        {/* Right: Results Card */}
        <section className="card">
          <div className="card-title-row">
            <h2 className="card-title">Prediction Output</h2>
            {result && (
              <span className="category-tag">{result.document.source_type.toUpperCase()}</span>
            )}
          </div>

          {!result ? (
            <div className="empty-state">
              <Sparkles size={34} color="#2563eb" />
              <h3>Ready to analyze</h3>
              <p>
                Provide news context or upload a PDF/DOCX document. The pipeline evaluates all
                trained classifiers automatically and returns the best-confidence category along with
                a predicted headline.
              </p>
              <div className="categories-cloud">
                {(health?.categories || [
                  'BUSINESS',
                  'ENTERTAINMENT',
                  'FOOD & DRINK',
                  'PARENTING',
                  'POLITICS',
                  'SPORTS',
                  'STYLE & BEAUTY',
                  'TRAVEL',
                  'WELLNESS',
                  'WORLD NEWS',
                ]).map((cat) => (
                  <span key={cat} className="category-tag">
                    {cat}
                  </span>
                ))}
              </div>
            </div>
          ) : (
            <div>
              <div className="headline-box">
                <div className="headline-box-top">
                  <span className="headline-box-label">Predicted Headline</span>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={handleCopyHeadline}
                    title="Copy predicted headline"
                    aria-label="Copy predicted headline"
                  >
                    {copiedHeadline ? <Check size={15} color="#059669" /> : <Copy size={15} />}
                  </button>
                </div>
                <p className="headline-box-text">{result.predicted_headline}</p>
              </div>

              <div className="prediction-hero">
                <div className="prediction-hero-label">Predicted Category</div>
                <div className="prediction-hero-main">
                  <span className="prediction-category">{result.predicted_category}</span>
                  <span className="prediction-confidence">
                    {(result.confidence * 100).toFixed(1)}% confidence
                  </span>
                </div>
                <div className="prediction-meta">
                  {result.low_confidence ? (
                    <>Below {Math.round((result.confidence_threshold || 0.8) * 100)}% confidence threshold</>
                  ) : (
                    <>
                      <CheckCircle2
                        size={13}
                        color="#059669"
                        style={{ verticalAlign: '-2px', marginRight: 5 }}
                      />
                      Meets {Math.round((result.confidence_threshold || 0.8) * 100)}%+ confidence threshold
                    </>
                  )}{' '}
                  · {result.token_count} informative tokens analyzed
                </div>
              </div>

              {result.low_confidence && (
                <div className="alert-warning" role="status">
                  <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>More Context Recommended (&lt; 80% Confidence)</strong>
                    <span>
                      {result.confidence_message ||
                        'Confidence is below 80%. Please provide more descriptive news context so the model can predict more accurately.'}
                    </span>
                  </div>
                </div>
              )}

              <div className="section-heading">
                <span>Category Confidence Breakdown</span>
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => setShowAllScores((v) => !v)}
                >
                  {showAllScores ? 'Show top 5' : 'Show all 10'}
                </button>
              </div>
              <div className="score-list">
                {visibleScores.map((item, index) => (
                  <div key={item.category}>
                    <div className="score-row-top">
                      <span>{item.category}</span>
                      <span>{(item.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="score-bar-track">
                      <div
                        className={`score-bar-fill ${index === 0 ? 'top' : ''}`}
                        style={{ width: `${Math.max(item.confidence * 100, 1.5)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              {result.top_keywords?.length > 0 && (
                <>
                  <div className="section-heading">
                    <span>Top Influential Keywords</span>
                  </div>
                  <div className="keywords-wrap">
                    {result.top_keywords.map((kw) => (
                      <span key={kw.term} className="keyword-pill">
                        <Hash size={12} color="#2563eb" />
                        {kw.term}
                        <span className="keyword-weight">{kw.weight.toFixed(2)}</span>
                      </span>
                    ))}
                  </div>
                </>
              )}

              <div className="section-heading">
                <span>Extracted Input Preview</span>
              </div>
              <div className="doc-stats">
                {result.document.filename && <span>File: {result.document.filename}</span>}
                {result.document.page_count != null && (
                  <span>Pages: {result.document.page_count}</span>
                )}
                <span>Words: {result.document.word_count}</span>
                <span>Chars: {result.document.char_count}</span>
              </div>
              <div className="preview-box">{result.document.preview}</div>

              {result.model_evaluations?.length > 0 && (
                <>
                  <div className="section-heading">
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <Cpu size={14} />
                      Pipeline Models &amp; Selection Rationale
                    </span>
                  </div>
                  {result.selection_reason && (
                    <div className="selection-reason-box">{result.selection_reason}</div>
                  )}
                  <div className="model-eval-list">
                    {result.model_evaluations.map((m) => (
                      <div
                        key={m.model_id}
                        className={`model-eval-card ${m.selected ? 'selected' : ''}`}
                      >
                        <div className="model-eval-top">
                          <span className="model-eval-name">
                            {m.model_label}
                            {m.selected && <span className="selected-badge">Selected</span>}
                          </span>
                          <span className="model-eval-acc">
                            Test Accuracy: {(m.benchmark_accuracy * 100).toFixed(2)}%
                          </span>
                        </div>
                        <div className="model-eval-sub">
                          <span>
                            Input Prediction: <strong>{m.predicted_category}</strong>
                          </span>
                          <span>
                            Input Confidence: <strong>{(m.confidence * 100).toFixed(1)}%</strong>
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          )}
        </section>
      </main>

      {history.length > 0 && (
        <section className="card history-card">
          <div className="card-title-row">
            <h2 className="card-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <History size={17} />
              Recent Classifications
            </h2>
            <button type="button" className="link-btn" onClick={() => setHistory([])}>
              Clear history
            </button>
          </div>
          <div className="history-list">
            {history.map((item) => (
              <button
                key={item.id}
                type="button"
                className="history-item"
                onClick={() => {
                  setResult(item.result)
                  setCopiedHeadline(false)
                }}
              >
                <div className="history-item-top">
                  <span className="history-badge">{item.result.predicted_category}</span>
                  <span className="history-conf">
                    {(item.result.confidence * 100).toFixed(1)}% ·{' '}
                    {item.result.document.source_type.toUpperCase()}
                  </span>
                </div>
                <div className="history-snippet">{item.title}</div>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  )
}
