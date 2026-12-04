
import { useRef, useState } from 'react'
import './App.css'

import AutomatedEdaPage from './components/AutomatedEdaPage'
import VisualizationsPage from './components/VisualizationsPage'
import MachineLearningPage from './components/MachineLearningPage'

const API_BASE_URL = 'http://127.0.0.1:8000'

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [dataset, setDataset] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')

  const [edaReports, setEdaReports] = useState({})
  const [edaLoading, setEdaLoading] = useState(false)
  const [edaError, setEdaError] = useState('')

  const [message, setMessage] = useState('')
  const [messages, setMessages] = useState([])
  const [chatLoading, setChatLoading] = useState(false)
  const [chatError, setChatError] = useState('')

  // Track datasets for which ML training has completed.
  const [trainedDatasets, setTrainedDatasets] = useState([])

  const fileInput = useRef(null)

  const navigation = [
    { name: 'Overview', icon: '◫' },
    { name: 'Data Explorer', icon: '▤' },
    { name: 'Automated EDA', icon: '◈' },
    { name: 'Visualizations', icon: '▥' },
    { name: 'Machine Learning', icon: '⌘' },
    { name: 'AI Assistant', icon: '✧' },
  ]

  // ==========================================
  // UPLOAD DATASET
  // ==========================================

  const uploadDataset = async (file) => {
    if (!file) return

    setUploading(true)
    setUploadError('')
    setEdaError('')
    setChatError('')

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch(
        `${API_BASE_URL}/dataset/upload`,
        {
          method: 'POST',
          body: formData,
        }
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          result.detail ||
          result.message ||
          'Dataset upload failed.'
        )
      }

      if (!result.dataset_id) {
        throw new Error('Backend did not return a dataset ID.')
      }

      setDataset({
        ...result,
        fileSize: file.size,
        fileType: file.name.split('.').pop().toUpperCase(),
      })

      setEdaReports({})
      setEdaError('')
      setEdaLoading(false)

      setMessages([])
      setMessage('')
      setChatError('')

      setActivePage('Data Explorer')

    } catch (error) {
      console.error('Dataset upload error:', error)

      setUploadError(
        error.message ||
        'Could not connect to the backend. Make sure FastAPI is running.'
      )
    } finally {
      setUploading(false)

      if (fileInput.current) {
        fileInput.current.value = ''
      }
    }
  }

  // ==========================================
  // AUTOMATED EDA
  // ==========================================

  const runAutomatedEda = async (refresh = false) => {
    if (!dataset?.dataset_id) {
      setEdaError('Please upload a dataset first.')
      return
    }

    setEdaLoading(true)
    setEdaError('')

    try {
      const query = refresh ? '?refresh=true' : ''

      const response = await fetch(
        `${API_BASE_URL}/dataset/${dataset.dataset_id}/eda${query}`,
        {
          method: 'POST',
        }
      )

      const result = await response.json()

      if (!response.ok) {
        throw new Error(
          result.detail ||
          result.message ||
          'Automated EDA failed.'
        )
      }

      const report = result.report || result.eda_report

      if (!report) {
        throw new Error('The backend did not return an EDA report.')
      }

      setEdaReports((previous) => ({
        ...previous,
        [dataset.dataset_id]: report,
      }))

    } catch (error) {
      console.error('Automated EDA error:', error)

      setEdaError(
        error.message ||
        'Could not run Automated EDA. Make sure FastAPI is running.'
      )
    } finally {
      setEdaLoading(false)
    }
  }

  // ==========================================
  // FILE INPUT
  // ==========================================

  const handleUpload = (event) => {
    const file = event.target.files?.[0]

    if (file) {
      uploadDataset(file)
    }
  }

  // ==========================================
  // AI ASSISTANT - BACKEND INTEGRATION
  // ==========================================

  const sendMessage = async (event) => {
    event.preventDefault()

    const question = message.trim()

    if (!question || chatLoading) return

    if (!dataset?.dataset_id) {
      setChatError('Please upload a dataset before asking questions.')
      return
    }

    setChatError('')
    setMessage('')

    setMessages((previous) => [
      ...previous,
      {
        role: 'user',
        text: question,
      },
    ])

    setChatLoading(true)

    try {
      const response = await fetch(
        `${API_BASE_URL}/chat/${dataset.dataset_id}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            question,
          }),
        }
      )

      const result = await response.json()

      if (!response.ok) {
        const detail =
          typeof result.detail === 'string'
            ? result.detail
            : JSON.stringify(result.detail || result)

        throw new Error(
          detail || 'AI Assistant request failed.'
        )
      }

      if (!result.answer) {
        throw new Error('The AI Assistant returned an empty answer.')
      }

      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          text: result.answer,
          toolCalled: result.tool_called,
          toolRequest: result.tool_request,
          analysisResult: result.analysis_result,
        },
      ])

    } catch (error) {
      console.error('AI Assistant error:', error)

      setChatError(
        error.message ||
        'Could not connect to the AI Assistant. Check whether FastAPI is running.'
      )
    } finally {
      setChatLoading(false)
    }
  }

  // ==========================================
  // CHAT MESSAGE DISPLAY
  // ==========================================

  const renderChatMessages = () => (
    <>
      {messages.map((item, index) => (
        <div
          className={`chat-message ${
            item.role === 'assistant'
              ? 'assistant-message'
              : 'user-message'
          }`}
          key={index}
          style={{
            padding: '12px 14px',
            marginBottom: '12px',
            borderRadius: '12px',
            background:
              item.role === 'assistant'
                ? '#f5f3ff'
                : '#f8fafc',
            border: '1px solid #eeeaf5',
          }}
        >
          <strong
            style={{
              display: 'block',
              marginBottom: '6px',
              color:
                item.role === 'assistant'
                  ? '#7652bd'
                  : '#475467',
              fontSize: '12px',
            }}
          >
            {item.role === 'assistant' ? '✦ DataPilot AI' : 'You'}
          </strong>

          <p
            style={{
              margin: 0,
              whiteSpace: 'pre-wrap',
              lineHeight: 1.6,
              overflowWrap: 'anywhere',
            }}
          >
            {item.text}
          </p>

          {item.toolCalled && (
            <div
              style={{
                marginTop: '12px',
                paddingTop: '10px',
                borderTop: '1px solid #e5def3',
                fontSize: '12px',
                color: '#68558c',
              }}
            >
              <strong>Python analysis executed ✓</strong>

              {item.toolRequest && (
                <p style={{ margin: '5px 0 0' }}>
                  Tool: {item.toolRequest.tool_name}
                </p>
              )}
            </div>
          )}
        </div>
      ))}

      {chatLoading && (
        <div
          className="chat-message assistant-message"
          style={{
            padding: '14px',
            marginBottom: '12px',
            borderRadius: '12px',
            background: '#f5f3ff',
            color: '#7652bd',
          }}
        >
          <strong>✦ DataPilot AI</strong>
          <p style={{ marginBottom: 0 }}>
            Analyzing your question...
          </p>
        </div>
      )}
    </>
  )

  // ==========================================
  // CHAT ERROR DISPLAY
  // ==========================================

  const renderChatError = () => {
    if (!chatError) return null

    return (
      <div
        role="alert"
        style={{
          background: '#fff1f0',
          color: '#b42318',
          border: '1px solid #fecdca',
          borderRadius: '10px',
          padding: '12px 14px',
          marginBottom: '14px',
          fontSize: '13px',
        }}
      >
        {chatError}
      </div>
    )
  }

  // ==========================================
  // CHAT INPUT
  // ==========================================

  const renderChatInput = () => (
    <form
      className="chat-input"
      onSubmit={sendMessage}
    >
      <input
        value={message}
        onChange={(event) => setMessage(event.target.value)}
        placeholder={
          dataset
            ? 'Ask something about your data...'
            : 'Upload a dataset to start chatting...'
        }
        disabled={!dataset || chatLoading}
      />

      <button
        type="submit"
        aria-label="Send message"
        disabled={!dataset || chatLoading || !message.trim()}
        style={{
          opacity:
            !dataset || chatLoading || !message.trim()
              ? 0.5
              : 1,
          cursor:
            !dataset || chatLoading || !message.trim()
              ? 'not-allowed'
              : 'pointer',
        }}
      >
        {chatLoading ? '…' : '↑'}
      </button>
    </form>
  )

  // ==========================================
  // FILE SIZE FORMATTER
  // ==========================================

  const formatSize = (bytes) => {
    if (!Number.isFinite(Number(bytes))) return 'N/A'

    return (
      (Number(bytes) / (1024 * 1024)).toFixed(2) +
      ' MB'
    )
  }

  // ==========================================
  // MAIN UI
  // ==========================================

  return (
    <div className="app-shell">

      {/* SIDEBAR */}

      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">✦</div>

          <div>
            <h2>
              DataPilot<span> AI</span>
            </h2>
            <p>DATA SCIENCE COPILOT</p>
          </div>
        </div>

        <div className="workspace">
          <div className="workspace-avatar">A</div>

          <div>
            <h4>My Workspace</h4>
            <p>Personal account</p>
          </div>

          <span className="workspace-arrow">⌄</span>
        </div>

        <p className="nav-label">WORKSPACE</p>

        <nav className="navigation">
          {navigation.map((item) => (
            <button
              key={item.name}
              className={`nav-item ${
                activePage === item.name ? 'active' : ''
              }`}
              onClick={() => setActivePage(item.name)}
            >
              <span className="nav-icon">
                {item.icon}
              </span>

              {item.name}

              {item.name === 'AI Assistant' && (
                <span className="new-tag">AI</span>
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">

          <div className="plan-card">
            <div className="plan-icon">✧</div>

            <h4>AI Data Copilot</h4>

            <p>
              Your intelligent data science workspace.
            </p>

            <button
              onClick={() => setActivePage('AI Assistant')}
            >
              Explore AI <span>→</span>
            </button>
          </div>

          <div className="profile">
            <div className="profile-avatar">A</div>

            <div>
              <h4>Data Scientist</h4>
              <p>Free workspace</p>
            </div>

            <span>•••</span>
          </div>

        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="main-content">

        <header className="topbar">

          <div className="breadcrumb">
            Workspace <span>/</span>
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-right">

            <span className="system-status">
              <span className="status-dot"></span>
              System ready
            </span>

            <button
              className="icon-button"
              aria-label="Notifications"
            >
              ♧
            </button>

            <div className="top-avatar">A</div>

          </div>
        </header>

        <div className="page-content">

          {/* PAGE HEADING */}

          <section className="welcome-section">

            <div>
              <p className="eyebrow">
                YOUR INTELLIGENT DATA WORKSPACE
              </p>

              <h1>
                {activePage === 'Overview'
                  ? <>Welcome to your <span>DataPilot.</span></>
                  : activePage}
              </h1>

              <p className="welcome-description">
                Turn raw data into meaningful insights with AI-powered
                data science tools.
              </p>
            </div>

            <button
              className="primary-button"
              onClick={() => fileInput.current?.click()}
              disabled={uploading}
            >
              <span>＋</span>
              {uploading ? 'Uploading...' : 'Upload Dataset'}
            </button>

            <input
              ref={fileInput}
              type="file"
              accept=".csv,.xlsx,.xls"
              hidden
              onChange={handleUpload}
            />

          </section>

          {/* DATA EXPLORER */}

          {activePage === 'Data Explorer' ? (

            <section className="explorer-page">

              {uploadError && (
                <div
                  role="alert"
                  style={{
                    background: '#fff1f0',
                    color: '#b42318',
                    border: '1px solid #fecdca',
                    borderRadius: '10px',
                    padding: '12px 16px',
                    marginBottom: '18px',
                  }}
                >
                  {uploadError}
                </div>
              )}

              {uploading && (
                <div
                  className="panel"
                  style={{ marginBottom: '18px' }}
                >
                  Uploading your dataset to the backend...
                </div>
              )}

              <div className="panel">

                <div className="panel-heading">

                  <div>
                    <h3>Dataset Information</h3>
                    <p>Details returned by your FastAPI backend</p>
                  </div>

                  <span className="panel-symbol">▤</span>

                </div>

                {dataset ? (

                  <>

                    <div className="dataset-details">

                      <p>
                        <strong>Filename:</strong> {dataset.filename}
                      </p>

                      <p>
                        <strong>File size:</strong> {formatSize(dataset.fileSize)}
                      </p>

                      <p>
                        <strong>File type:</strong> {dataset.fileType}
                      </p>

                      <p>
                        <strong>Rows:</strong> {dataset.total_rows ?? dataset.rows}
                      </p>

                      <p>
                        <strong>Columns:</strong> {dataset.total_columns ?? dataset.cols ?? dataset.columns?.length}
                      </p>

                      <p>
                        <strong>Missing values:</strong> {dataset.missing_values ?? dataset.missing}
                      </p>

                      <p>
                        <strong>Duplicate rows:</strong> {dataset.duplicate_rows ?? dataset.duplicates}
                      </p>

                      <p>
                        <strong>Status:</strong> Uploaded successfully
                      </p>

                      <p style={{ overflowWrap: 'anywhere' }}>
                        <strong>Dataset ID:</strong> {dataset.dataset_id}
                      </p>

                    </div>

                    <div style={{ marginTop: '16px' }}>

                      <button
                        className="primary-button"
                        disabled={edaLoading}
                        onClick={() => {
                          setActivePage('Automated EDA')

                          if (!edaReports[dataset.dataset_id]) {
                            runAutomatedEda(false)
                          }
                        }}
                      >
                        {edaLoading
                          ? 'Running EDA...'
                          : '◈ Run Automated EDA'}
                      </button>

                    </div>

                  </>

                ) : (

                  <p>
                    No dataset uploaded yet. Use Upload Dataset to get started.
                  </p>

                )}

              </div>

              {/* DATASET PREVIEW */}

              <div
                className="panel"
                style={{ marginTop: '20px' }}
              >

                <div className="panel-heading">

                  <div>
                    <h3>Dataset Preview</h3>

                    <p>
                      {dataset
                        ? `Showing the first ${dataset.preview?.length || 0} rows`
                        : 'Your uploaded data will appear here'}
                    </p>
                  </div>

                  <span className="panel-symbol">▥</span>

                </div>

                {dataset?.preview?.length > 0 ? (

                  <div style={{ width: '100%', overflowX: 'auto' }}>

                    <table
                      style={{
                        width: '100%',
                        borderCollapse: 'collapse',
                        textAlign: 'left',
                        fontSize: '13px',
                      }}
                    >

                      <thead>
                        <tr>

                          {(dataset.columns || []).map((column) => (
                            <th
                              key={column}
                              style={{
                                padding: '12px',
                                background: '#f5f3ff',
                                color: '#51446f',
                                borderBottom: '1px solid #e7e2f0',
                                whiteSpace: 'nowrap',
                              }}
                            >
                              {column}
                            </th>
                          ))}

                        </tr>
                      </thead>

                      <tbody>

                        {dataset.preview.map((row, rowIndex) => (
                          <tr key={rowIndex}>

                            {(dataset.columns || []).map((column) => (
                              <td
                                key={column}
                                style={{
                                  padding: '12px',
                                  borderBottom: '1px solid #eeeaf3',
                                  whiteSpace: 'nowrap',
                                }}
                              >
                                {row[column] === null ||
                                row[column] === undefined
                                  ? '—'
                                  : String(row[column])}
                              </td>
                            ))}

                          </tr>
                        ))}

                      </tbody>

                    </table>

                  </div>

                ) : (

                  <p>
                    {dataset
                      ? 'The backend did not return preview rows for this dataset.'
                      : 'Upload a CSV or Excel file to preview your data.'}
                  </p>

                )}

              </div>

            </section>

          ) : activePage === 'Automated EDA' ? (

            <AutomatedEdaPage
              dataset={dataset}
              edaReport={
                dataset
                  ? edaReports[dataset.dataset_id]
                  : null
              }
              loading={edaLoading}
              error={edaError}
              onRunEda={runAutomatedEda}
              onTriggerUpload={() => fileInput.current?.click()}
            />

          ) : activePage === 'Visualizations' ? (

            <VisualizationsPage
              dataset={dataset}
              edaReport={
                dataset
                  ? edaReports[dataset.dataset_id]
                  : null
              }
            />

          ) : activePage === 'Machine Learning' ? (

            <MachineLearningPage
              dataset={dataset}
              onModelTrained={(datasetId) => {
                setTrainedDatasets((previous) =>
                  previous.includes(datasetId)
                    ? previous
                    : [...previous, datasetId]
                )
              }}
            />

          ) : activePage === 'AI Assistant' ? (

            /* =====================================
               DEDICATED AI ASSISTANT PAGE
            ====================================== */

            <section className="assistant-page">

              <div className="panel assistant-panel">

                <div className="panel-heading">
                  <div>
                    <h3>AI Data Assistant</h3>
                    <p>
                      Ask questions and explore your uploaded dataset
                    </p>
                  </div>

                  <span className="ai-badge">
                    ✧ AI POWERED
                  </span>
                </div>

                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '10px',
                    padding: '12px 14px',
                    marginBottom: '18px',
                    background: '#f8f6ff',
                    borderRadius: '10px',
                    fontSize: '13px',
                    color: '#655483',
                  }}
                >
                  <span>▤</span>

                  <span>
                    {dataset
                      ? `Connected dataset: ${dataset.filename}`
                      : 'No dataset connected. Upload a dataset to begin.'}
                  </span>
                </div>

                <div className="assistant-intro">
                  <div className="assistant-icon">✦</div>

                  <h3>What would you like to explore?</h3>

                  <p>
                    Ask about statistics, correlations, patterns,
                    column information, and more.
                  </p>
                </div>

                <div
                  className="chat-messages"
                  style={{
                    minHeight: '180px',
                    maxHeight: '420px',
                    overflowY: 'auto',
                    padding: '8px 2px',
                  }}
                >

                  {messages.length === 0 && !chatLoading && (
                    <div
                      style={{
                        textAlign: 'center',
                        color: '#8a8298',
                        padding: '20px 10px',
                        fontSize: '13px',
                      }}
                    >
                      Your conversation will appear here.
                      <p>
                        Try asking: "How many rows and columns are in my dataset?"
                      </p>
                    </div>
                  )}

                  {renderChatMessages()}

                </div>

                {renderChatError()}

                {renderChatInput()}

                <p className="assistant-note">
                  Powered by Gemini, Python analysis tools, and your uploaded dataset.
                </p>

              </div>

            </section>

          ) : (

            <>

              {/* OVERVIEW STAT CARDS */}

              <section className="stats-grid">

                <div className="stat-card">
                  <div className="stat-top">
                    <span>DATASETS</span>
                    <span className="stat-icon purple">▤</span>
                  </div>

                  <h2>{dataset ? '1' : '0'}</h2>
                  <p>{dataset ? 'Dataset uploaded' : 'No datasets yet'}</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>EDA REPORTS</span>
                    <span className="stat-icon blue">◈</span>
                  </div>

                  <h2>{Object.keys(edaReports).length}</h2>
                  <p>Analysis reports generated</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>ML MODELS</span>
                    <span className="stat-icon green">⌘</span>
                  </div>

                  <h2>{trainedDatasets.length}</h2>
                  <p>Datasets with trained models</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>AI INSIGHTS</span>
                    <span className="stat-icon orange">✧</span>
                  </div>

                  <h2>
                    {messages.filter((item) => item.role === 'assistant').length}
                  </h2>
                  <p>AI responses generated</p>
                </div>

              </section>

              {/* UPLOAD AND AI PANELS */}

              <section className="main-grid">

                <div className="panel upload-panel">

                  <div className="panel-heading">
                    <div>
                      <h3>Dataset Explorer</h3>
                      <p>Start your data science journey</p>
                    </div>

                    <span className="panel-symbol">▤</span>
                  </div>

                  <div
                    className="upload-zone"
                    onClick={() => fileInput.current?.click()}
                    onDragOver={(event) => event.preventDefault()}
                    onDrop={(event) => {
                      event.preventDefault()

                      const file = event.dataTransfer.files[0]

                      if (file) {
                        uploadDataset(file)
                      }
                    }}
                  >

                    <div className="upload-icon">↑</div>

                    <h3>Upload your dataset</h3>

                    <p>
                      Drag and drop your file here or browse files
                    </p>

                    <button
                      className="browse-button"
                      type="button"
                      disabled={uploading}
                    >
                      Browse Files
                    </button>

                    <span className="file-types">
                      CSV · XLSX · XLS
                    </span>

                  </div>

                  {uploading && (
                    <p style={{ marginTop: '12px' }}>
                      Uploading dataset...
                    </p>
                  )}

                  {uploadError && (
                    <p
                      role="alert"
                      style={{
                        color: '#b42318',
                        marginTop: '12px',
                      }}
                    >
                      {uploadError}
                    </p>
                  )}

                  {dataset && (
                    <div className="dataset-file">
                      <div className="file-icon">▤</div>

                      <div className="file-info">
                        <strong>{dataset.filename}</strong>
                        <span>{formatSize(dataset.fileSize)}</span>
                      </div>

                      <span className="uploaded-check">✓</span>
                    </div>
                  )}

                </div>

                {/* OVERVIEW AI ASSISTANT */}

                <div className="panel assistant-panel">

                  <div className="panel-heading">
                    <div>
                      <h3>AI Data Assistant</h3>
                      <p>Your intelligent analysis companion</p>
                    </div>

                    <span className="ai-badge">
                      ✧ AI POWERED
                    </span>
                  </div>

                  <div className="assistant-intro">
                    <div className="assistant-icon">✦</div>

                    <h3>What would you like to explore?</h3>

                    <p>
                      Ask questions about your data and discover
                      meaningful insights.
                    </p>
                  </div>

                  <div className="chat-messages">
                    {renderChatMessages()}
                  </div>

                  {renderChatError()}

                  {renderChatInput()}

                  <p className="assistant-note">
                    Powered by Gemini and Python analysis tools.
                  </p>

                  <button
                    type="button"
                    onClick={() => setActivePage('AI Assistant')}
                    style={{
                      marginTop: '12px',
                      background: 'none',
                      border: 'none',
                      color: '#7652bd',
                      cursor: 'pointer',
                      fontWeight: 600,
                    }}
                  >
                    Open full AI Assistant →
                  </button>

                </div>

              </section>

              {/* QUICK TOOLS */}

              <section className="tools-section">

                <div className="section-heading">
                  <div>
                    <h3>Explore your tools</h3>
                    <p>
                      Everything you need for your data science workflow.
                    </p>
                  </div>

                  <span className="tools-label">6 TOOLS</span>
                </div>

                <div className="tools-grid">

                  {[
                    {
                      icon: '▤',
                      title: 'Data Explorer',
                      description: 'Inspect and understand your dataset.',
                      color: 'purple',
                    },
                    {
                      icon: '◈',
                      title: 'Automated EDA',
                      description: 'Discover patterns and data quality.',
                      color: 'blue',
                    },
                    {
                      icon: '▥',
                      title: 'Visualizations',
                      description: 'Create meaningful data charts.',
                      color: 'green',
                    },
                    {
                      icon: '⌘',
                      title: 'Machine Learning',
                      description: 'Build and evaluate ML models.',
                      color: 'orange',
                    },
                    {
                      icon: '✧',
                      title: 'AI Assistant',
                      description: 'Explore your data using AI.',
                      color: 'pink',
                    },
                    {
                      icon: '▣',
                      title: 'Reports',
                      description: 'Generate analysis reports.',
                      color: 'cyan',
                    },
                  ].map((tool) => (
                    <button
                      className="tool-card"
                      key={tool.title}
                      onClick={() => setActivePage(tool.title)}
                    >
                      <span className={`tool-icon ${tool.color}`}>
                        {tool.icon}
                      </span>

                      <span className="tool-text">
                        <strong>{tool.title}</strong>
                        <small>{tool.description}</small>
                      </span>

                      <span className="tool-arrow">↗</span>
                    </button>
                  ))}

                </div>

              </section>

              <footer>
                <span>✦ DataPilot AI</span>
                <span>
                  Intelligent Data Science Workspace · v1.0
                </span>
              </footer>

            </>

          )}

        </div>
      </main>
    </div>
  )
}

export default App
