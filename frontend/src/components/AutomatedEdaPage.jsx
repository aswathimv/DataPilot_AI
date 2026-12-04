import { useMemo, useState } from 'react'

const SECTION_TABS = [
  { id: 'all', label: 'All Sections' },
  { id: 'overview', label: 'Overview' },
  { id: 'statistics', label: 'Statistics' },
  { id: 'quality', label: 'Missing & Duplicates' },
  { id: 'outliers', label: 'Outliers' },
  { id: 'correlations', label: 'Correlations' },
  { id: 'charts', label: 'Interactive Charts' },
  { id: 'insights', label: 'AI Insights' },
]

function formatNumber(value, decimals = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '—'
  }
  const num = Number(value)
  if (Number.isInteger(num)) {
    return num.toLocaleString()
  }
  return num.toLocaleString(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: decimals,
  })
}

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function getRoleBadgeClass(role) {
  if (role === 'Numerical') return 'eda-badge purple'
  if (role === 'Categorical') return 'eda-badge blue'
  if (role === 'Date/Time') return 'eda-badge green'
  if (role === 'Possible Identifier') return 'eda-badge orange'
  return 'eda-badge neutral'
}

function getSeverityBadgeClass(severity) {
  if (severity === 'None') return 'eda-badge green'
  if (severity === 'Low') return 'eda-badge blue'
  if (severity === 'Moderate') return 'eda-badge orange'
  if (severity === 'High') return 'eda-badge danger'
  return 'eda-badge neutral'
}

function getCorrelationCellStyle(value) {
  if (value === null || value === undefined) {
    return { background: '#f7f6fb', color: '#858398' }
  }
  const clamped = Math.max(-1, Math.min(1, Number(value)))
  const intensity = Math.abs(clamped)
  if (clamped >= 0) {
    const alpha = (0.08 + intensity * 0.62).toFixed(2)
    return {
      background: `rgba(118, 87, 214, ${alpha})`,
      color: intensity > 0.55 ? '#ffffff' : '#29253d',
    }
  }
  const alpha = (0.08 + intensity * 0.62).toFixed(2)
  return {
    background: `rgba(77, 131, 215, ${alpha})`,
    color: intensity > 0.55 ? '#ffffff' : '#29253d',
  }
}

function HistogramChart({ columnName, stats }) {
  const [hoveredIndex, setHoveredIndex] = useState(null)
  const counts = stats?.histogram?.counts || []
  const edges = stats?.histogram?.bin_edges || []
  const maxCount = Math.max(...counts, 1)

  if (!counts.length || edges.length < 2) {
    return <p className="eda-empty-note">Histogram data is unavailable for {columnName}.</p>
  }

  const width = 560
  const height = 220
  const padLeft = 42
  const padRight = 16
  const padTop = 18
  const padBottom = 34
  const plotWidth = width - padLeft - padRight
  const plotHeight = height - padTop - padBottom
  const barSlot = plotWidth / counts.length
  const barWidth = Math.max(8, barSlot - 6)

  const hoveredBar =
    hoveredIndex !== null && counts[hoveredIndex] !== undefined
      ? {
          count: counts[hoveredIndex],
          start: edges[hoveredIndex],
          end: edges[hoveredIndex + 1],
        }
      : null

  return (
    <div className="eda-chart-box">
      <div className="eda-chart-meta">
        <span>Distribution of <strong>{columnName}</strong></span>
        <span className="eda-hover-readout">
          {hoveredBar
            ? `Range [${formatNumber(hoveredBar.start)} – ${formatNumber(hoveredBar.end)}]: ${hoveredBar.count.toLocaleString()} rows`
            : 'Hover a bar to inspect bin count'}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="eda-svg-chart"
        role="img"
        aria-label={`Histogram of ${columnName}`}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = padTop + plotHeight - tick * plotHeight
          const val = Math.round(tick * maxCount)
          return (
            <g key={tick}>
              <line
                x1={padLeft}
                x2={width - padRight}
                y1={y}
                y2={y}
                stroke="#eceaf3"
                strokeDasharray={tick === 0 ? undefined : '3 3'}
              />
              <text
                x={padLeft - 6}
                y={y + 3}
                textAnchor="end"
                fontSize="10"
                fill="#858398"
              >
                {val}
              </text>
            </g>
          )
        })}

        {counts.map((count, index) => {
          const barHeight = (count / maxCount) * plotHeight
          const x = padLeft + index * barSlot + (barSlot - barWidth) / 2
          const y = padTop + plotHeight - barHeight
          const isHovered = hoveredIndex === index
          return (
            <g
              key={index}
              onMouseEnter={() => setHoveredIndex(index)}
              onMouseLeave={() => setHoveredIndex(null)}
              style={{ cursor: 'pointer' }}
            >
              <rect
                x={x}
                y={y}
                width={barWidth}
                height={Math.max(barHeight, 2)}
                rx="4"
                fill={isHovered ? '#5c3dc4' : '#7657d6'}
                opacity={hoveredIndex !== null && !isHovered ? 0.55 : 0.92}
              />
            </g>
          )
        })}

        <text x={padLeft} y={height - 10} fontSize="10" fill="#858398">
          {formatNumber(edges[0])}
        </text>
        <text
          x={padLeft + plotWidth / 2}
          y={height - 10}
          textAnchor="middle"
          fontSize="10"
          fill="#858398"
        >
          {formatNumber(edges[Math.floor(edges.length / 2)])}
        </text>
        <text
          x={width - padRight}
          y={height - 10}
          textAnchor="end"
          fontSize="10"
          fill="#858398"
        >
          {formatNumber(edges[edges.length - 1])}
        </text>
      </svg>

      {/* Five-number summary strip */}
      <div className="eda-boxplot-strip">
        <div><span>Min</span><strong>{formatNumber(stats.min)}</strong></div>
        <div><span>Q1 (25%)</span><strong>{formatNumber(stats.Q1)}</strong></div>
        <div><span>Median</span><strong>{formatNumber(stats.median)}</strong></div>
        <div><span>Mean</span><strong>{formatNumber(stats.mean)}</strong></div>
        <div><span>Q3 (75%)</span><strong>{formatNumber(stats.Q3)}</strong></div>
        <div><span>Max</span><strong>{formatNumber(stats.max)}</strong></div>
      </div>
    </div>
  )
}

function HorizontalBarChart({ title, entries, totalCount, barColor = '#7657d6' }) {
  const [hoveredKey, setHoveredKey] = useState(null)

  if (!entries.length) {
    return <p className="eda-empty-note">No records available for {title}.</p>
  }

  const maxVal = Math.max(...entries.map(([, val]) => val), 1)

  return (
    <div className="eda-hbar-list">
      {entries.map(([label, value]) => {
        const pctOfMax = (value / maxVal) * 100
        const sharePct = totalCount ? ((value / totalCount) * 100).toFixed(1) : '0.0'
        const isHovered = hoveredKey === label
        return (
          <div
            key={label}
            className={`eda-hbar-row ${isHovered ? 'hovered' : ''}`}
            onMouseEnter={() => setHoveredKey(label)}
            onMouseLeave={() => setHoveredKey(null)}
          >
            <div className="eda-hbar-label" title={label}>
              <span>{label}</span>
              <strong>
                {value.toLocaleString()} ({sharePct}%)
              </strong>
            </div>
            <div className="eda-hbar-track">
              <div
                className="eda-hbar-fill"
                style={{
                  width: `${Math.max(pctOfMax, 2)}%`,
                  background: barColor,
                }}
              />
            </div>
          </div>
        )
      })}
    </div>
  )
}

function AutomatedEdaPage({
  dataset,
  edaReport,
  loading,
  error,
  onRunEda,
  onTriggerUpload,
}) {
  const [activeTab, setActiveTab] = useState('all')
  const [selectedNumCol, setSelectedNumCol] = useState('')
  const [selectedCatCol, setSelectedCatCol] = useState('')
  const [selectedDateCol, setSelectedDateCol] = useState('')
  const [outlierMethodTab, setOutlierMethodTab] = useState('iqr')
  const [selectedCorrPair, setSelectedCorrPair] = useState(null)

  const numericalCols = useMemo(
    () => Object.keys(edaReport?.numerical_analysis || {}),
    [edaReport]
  )
  const categoricalCols = useMemo(
    () => Object.keys(edaReport?.categorical_analysis || {}),
    [edaReport]
  )
  const datetimeCols = useMemo(
    () => Object.keys(edaReport?.datetime_analysis || {}),
    [edaReport]
  )

  const activeNumCol =
    selectedNumCol && numericalCols.includes(selectedNumCol)
      ? selectedNumCol
      : numericalCols[0] || ''

  const activeCatCol =
    selectedCatCol && categoricalCols.includes(selectedCatCol)
      ? selectedCatCol
      : categoricalCols[0] || ''

  const activeDateCol =
    selectedDateCol && datetimeCols.includes(selectedDateCol)
      ? selectedDateCol
      : datetimeCols[0] || ''

  const correlationPairs = useMemo(() => {
    const matrix = edaReport?.correlation_analysis
    if (!matrix) return []
    const cols = Object.keys(matrix)
    const pairs = []
    for (let i = 0; i < cols.length; i += 1) {
      for (let j = i + 1; j < cols.length; j += 1) {
        const colA = cols[i]
        const colB = cols[j]
        const value = matrix[colA]?.[colB]
        if (value !== null && value !== undefined && !Number.isNaN(Number(value))) {
          pairs.push({
            colA,
            colB,
            value: Number(value),
            absValue: Math.abs(Number(value)),
          })
        }
      }
    }
    return pairs.sort((a, b) => b.absValue - a.absValue)
  }, [edaReport])

  if (!dataset) {
    return (
      <section className="eda-page">
        <div className="panel eda-empty-state">
          <div className="eda-empty-icon">◈</div>
          <h3>No dataset selected for Automated EDA</h3>
          <p>
            Upload a CSV or Excel dataset first to run statistical profiling,
            missing-value & duplicate checks, outlier detection, correlation heatmaps,
            interactive charts, and AI-generated insights.
          </p>
          <button className="primary-button" onClick={onTriggerUpload}>
            <span>＋</span> Upload Dataset
          </button>
        </div>
      </section>
    )
  }

  const overview = edaReport?.dataset_overview
  const columnRoles = edaReport?.column_roles || {}
  const missingAnalysis = edaReport?.missing_value_analysis
  const duplicateAnalysis = edaReport?.duplicate_analysis
  const outlierAnalysis = edaReport?.outlier_analysis
  const outlierSummary = outlierAnalysis?.summary
  const correlationMatrix = edaReport?.correlation_analysis
  const insights = edaReport?.automated_insights || []
  const aiInsights = edaReport?.ai_insights

  const showSection = (sectionId) => activeTab === 'all' || activeTab === sectionId

  const totalRows = overview?.total_rows || dataset.total_rows || 0
  const iqrColumns = Object.entries(outlierAnalysis?.iqr_by_column || {})
  const zscoreColumns = Object.entries(outlierAnalysis?.zscore_by_column || {})
  const sampleFlagged = outlierAnalysis?.flagged_records || []

  return (
    <section className="eda-page">
      {/* Control Banner */}
      <div className="panel eda-control-bar">
        <div className="eda-control-left">
          <span className="eda-dataset-pill">▤ {dataset.filename}</span>
          <span className="eda-dataset-meta">
            {totalRows.toLocaleString()} rows · {(overview?.total_columns || dataset.total_columns).toLocaleString()} columns
          </span>
        </div>

        <div className="eda-control-actions">
          <button
            className="primary-button"
            onClick={() => onRunEda(Boolean(edaReport))}
            disabled={loading}
          >
            {loading
              ? 'Running Automated EDA...'
              : edaReport
                ? '↻ Re-run EDA'
                : '◈ Run Automated EDA'}
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="eda-error-alert">
          {error}
        </div>
      )}

      {loading && (
        <div className="panel eda-loading-banner">
          <div className="eda-spinner" aria-hidden="true" />
          <div>
            <strong>Analyzing dataset with Python EDA pipeline...</strong>
            <p>
              Computing column roles, summary statistics, missing & duplicate audits,
              IQR/Z-Score/Isolation Forest outliers, correlations, and AI insights.
            </p>
          </div>
        </div>
      )}

      {!loading && !edaReport && (
        <div className="panel eda-empty-state">
          <div className="eda-empty-icon">◈</div>
          <h3>Ready to run Automated EDA on {dataset.filename}</h3>
          <p>
            Click <strong>Run Automated EDA</strong> above to execute your Python EDA
            modules and populate statistical summaries, quality checks, interactive charts,
            and AI insights.
          </p>
          <button className="primary-button" onClick={() => onRunEda(false)}>
            ◈ Start Automated EDA
          </button>
        </div>
      )}

      {edaReport && (
        <>
          {/* Section Filter Tabs */}
          <div className="eda-tabs" role="tablist" aria-label="EDA report sections">
            {SECTION_TABS.map((tab) => (
              <button
                key={tab.id}
                role="tab"
                aria-selected={activeTab === tab.id}
                className={`eda-tab ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* 1. DATASET OVERVIEW */}
          {showSection('overview') && (
            <div className="eda-section">
              <div className="stats-grid eda-kpi-grid">
                <div className="stat-card">
                  <div className="stat-top">
                    <span>TOTAL ROWS</span>
                    <span className="stat-icon purple">▤</span>
                  </div>
                  <h2>{formatNumber(overview?.total_rows)}</h2>
                  <p>Memory: {formatBytes(overview?.memory_usage_bytes)}</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>TOTAL COLUMNS</span>
                    <span className="stat-icon blue">▥</span>
                  </div>
                  <h2>{formatNumber(overview?.total_columns)}</h2>
                  <p>
                    {numericalCols.length} numerical · {categoricalCols.length} categorical
                  </p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>MISSING CELLS</span>
                    <span className="stat-icon orange">⚠</span>
                  </div>
                  <h2>{formatNumber(overview?.total_missing_values)}</h2>
                  <p>{formatNumber(overview?.missing_percentage)}% of all cells</p>
                </div>

                <div className="stat-card">
                  <div className="stat-top">
                    <span>DUPLICATE ROWS</span>
                    <span className="stat-icon pink">⧉</span>
                  </div>
                  <h2>{formatNumber(overview?.duplicate_rows)}</h2>
                  <p>{formatNumber(overview?.duplicate_percentage)}% of rows</p>
                </div>
              </div>

              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Dataset Overview & Column Roles</h3>
                    <p>Detected data types, cardinality, and suggested analytical roles</p>
                  </div>
                  <span className="panel-symbol">▤</span>
                </div>

                <div className="eda-table-wrap">
                  <table className="eda-table">
                    <thead>
                      <tr>
                        <th>Column</th>
                        <th>Data Type</th>
                        <th>Suggested Role</th>
                        <th>Unique Values</th>
                        <th>Unique %</th>
                        <th>Missing</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(columnRoles).map(([column, roleInfo]) => {
                        const missingCol = missingAnalysis?.per_column?.find(
                          (item) => item.column === column
                        )
                        return (
                          <tr key={column}>
                            <td><strong>{column}</strong></td>
                            <td><code>{roleInfo.data_type}</code></td>
                            <td>
                              <span className={getRoleBadgeClass(roleInfo.suggested_role)}>
                                {roleInfo.suggested_role}
                              </span>
                            </td>
                            <td>{formatNumber(roleInfo.unique_count)}</td>
                            <td>{formatNumber(roleInfo.unique_percentage)}%</td>
                            <td>
                              {missingCol
                                ? `${formatNumber(missingCol.missing_count)} (${formatNumber(missingCol.missing_percentage)}%)`
                                : '0 (0%)'}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* 2. STATISTICAL SUMMARY */}
          {showSection('statistics') && (
            <div className="eda-section">
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Numerical Statistical Summary</h3>
                    <p>Central tendency, dispersion, quartiles, skewness, and kurtosis</p>
                  </div>
                  <span className="panel-symbol">∑</span>
                </div>

                {numericalCols.length > 0 ? (
                  <div className="eda-table-wrap">
                    <table className="eda-table">
                      <thead>
                        <tr>
                          <th>Column</th>
                          <th>Valid</th>
                          <th>Missing</th>
                          <th>Mean</th>
                          <th>Median</th>
                          <th>Std Dev</th>
                          <th>Min</th>
                          <th>Q1</th>
                          <th>Q3</th>
                          <th>Max</th>
                          <th>Skewness</th>
                          <th>Kurtosis</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(edaReport.numerical_analysis || {}).map(([col, stats]) => (
                          <tr key={col}>
                            <td>
                              <strong>{col}</strong>
                              {stats.is_constant && (
                                <span className="eda-badge orange" style={{ marginLeft: '6px' }}>
                                  Constant
                                </span>
                              )}
                            </td>
                            <td>{formatNumber(stats.valid_count)}</td>
                            <td>{formatNumber(stats.missing_count)}</td>
                            <td>{formatNumber(stats.mean)}</td>
                            <td>{formatNumber(stats.median)}</td>
                            <td>{formatNumber(stats.std_dev)}</td>
                            <td>{formatNumber(stats.min)}</td>
                            <td>{formatNumber(stats.Q1)}</td>
                            <td>{formatNumber(stats.Q3)}</td>
                            <td>{formatNumber(stats.max)}</td>
                            <td>{formatNumber(stats.skewness)}</td>
                            <td>{formatNumber(stats.kurtosis)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="eda-empty-note">No numerical columns detected in this dataset.</p>
                )}
              </div>

              {categoricalCols.length > 0 && (
                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Categorical Feature Summary</h3>
                      <p>Cardinality and dominant category frequencies</p>
                    </div>
                    <span className="panel-symbol">▥</span>
                  </div>

                  <div className="eda-table-wrap">
                    <table className="eda-table">
                      <thead>
                        <tr>
                          <th>Column</th>
                          <th>Unique</th>
                          <th>Missing</th>
                          <th>Most Frequent</th>
                          <th>Top Count</th>
                          <th>Least Frequent</th>
                          <th>Lowest Count</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(edaReport.categorical_analysis || {}).map(([col, stats]) => (
                          <tr key={col}>
                            <td><strong>{col}</strong></td>
                            <td>{formatNumber(stats.unique_count)}</td>
                            <td>{formatNumber(stats.missing_count)}</td>
                            <td>{stats.most_frequent_value}</td>
                            <td>{formatNumber(stats.most_frequent_count)}</td>
                            <td>{stats.least_frequent_value}</td>
                            <td>{formatNumber(stats.least_frequent_count)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {datetimeCols.length > 0 && (
                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Date/Time Feature Summary</h3>
                      <p>Temporal range and valid date coverage</p>
                    </div>
                    <span className="panel-symbol">⏱</span>
                  </div>

                  <div className="eda-table-wrap">
                    <table className="eda-table">
                      <thead>
                        <tr>
                          <th>Column</th>
                          <th>Valid Count</th>
                          <th>Missing</th>
                          <th>Minimum Date</th>
                          <th>Maximum Date</th>
                          <th>Span (Days)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(edaReport.datetime_analysis || {}).map(([col, stats]) => (
                          <tr key={col}>
                            <td><strong>{col}</strong></td>
                            <td>{formatNumber(stats.valid_count)}</td>
                            <td>{formatNumber(stats.missing_count)}</td>
                            <td>{stats.minimum_date}</td>
                            <td>{stats.maximum_date}</td>
                            <td>{formatNumber(stats.date_range_days)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 3. MISSING-VALUE & DUPLICATE ANALYSIS */}
          {showSection('quality') && (
            <div className="eda-section eda-two-col">
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Missing-Value Analysis</h3>
                    <p>
                      {formatNumber(missingAnalysis?.columns_with_missing)} of{' '}
                      {formatNumber(overview?.total_columns)} columns contain missing values
                    </p>
                  </div>
                  <span className="panel-symbol">⚠</span>
                </div>

                <div className="eda-mini-metrics">
                  <div>
                    <span>Total Missing</span>
                    <strong>{formatNumber(missingAnalysis?.total_missing_values)}</strong>
                  </div>
                  <div>
                    <span>Missing %</span>
                    <strong>{formatNumber(missingAnalysis?.missing_percentage)}%</strong>
                  </div>
                  <div>
                    <span>Complete Rows</span>
                    <strong>{formatNumber(missingAnalysis?.complete_rows_percentage)}%</strong>
                  </div>
                </div>

                <div className="eda-table-wrap" style={{ marginTop: '14px' }}>
                  <table className="eda-table">
                    <thead>
                      <tr>
                        <th>Column</th>
                        <th>Missing</th>
                        <th>Missing %</th>
                        <th>Severity</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(missingAnalysis?.per_column || []).map((item) => (
                        <tr key={item.column}>
                          <td><strong>{item.column}</strong></td>
                          <td>{formatNumber(item.missing_count)}</td>
                          <td>{formatNumber(item.missing_percentage)}%</td>
                          <td>
                            <span className={getSeverityBadgeClass(item.severity)}>
                              {item.severity}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Duplicate Analysis</h3>
                    <p>Exact duplicate rows and duplicated column names</p>
                  </div>
                  <span className="panel-symbol">⧉</span>
                </div>

                <div className="eda-mini-metrics">
                  <div>
                    <span>Unique Rows</span>
                    <strong>{formatNumber(duplicateAnalysis?.unique_rows)}</strong>
                  </div>
                  <div>
                    <span>Duplicate Rows</span>
                    <strong>{formatNumber(duplicateAnalysis?.duplicate_rows)}</strong>
                  </div>
                  <div>
                    <span>Duplicate %</span>
                    <strong>{formatNumber(duplicateAnalysis?.duplicate_percentage)}%</strong>
                  </div>
                </div>

                <div className="eda-dup-bar-card">
                  <div className="eda-dup-bar-labels">
                    <span>Unique records ({formatNumber(100 - (duplicateAnalysis?.duplicate_percentage || 0))}%)</span>
                    <span>Duplicates ({formatNumber(duplicateAnalysis?.duplicate_percentage || 0)}%)</span>
                  </div>
                  <div className="eda-dup-track">
                    <div
                      className="eda-dup-unique"
                      style={{
                        width: `${Math.max(0, 100 - (duplicateAnalysis?.duplicate_percentage || 0))}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="eda-dup-status">
                  {duplicateAnalysis?.has_duplicates ? (
                    <span className="eda-badge orange">
                      Action recommended: {formatNumber(duplicateAnalysis.duplicate_rows)} duplicate rows detected
                    </span>
                  ) : (
                    <span className="eda-badge green">
                      Clean: No duplicate rows or duplicate column names detected
                    </span>
                  )}

                  {duplicateAnalysis?.duplicate_columns?.length > 0 && (
                    <p className="eda-empty-note" style={{ marginTop: '10px' }}>
                      Duplicate column names: {duplicateAnalysis.duplicate_columns.join(', ')}
                    </p>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* 4. OUTLIER DETECTION */}
          {showSection('outliers') && (
            <div className="eda-section">
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Outlier Detection (IQR · Z-Score · Isolation Forest)</h3>
                    <p>Multi-method consensus outlier screening from your Python detector</p>
                  </div>
                  <span className="panel-symbol">◎</span>
                </div>

                {outlierSummary ? (
                  <>
                    <div className="eda-mini-metrics eda-four-metrics">
                      <div>
                        <span>Flagged Rows</span>
                        <strong>
                          {formatNumber(outlierSummary.unique_flagged_rows)} ({formatNumber(outlierSummary.flagged_percentage)}%)
                        </strong>
                      </div>
                      <div>
                        <span>1 Method</span>
                        <strong>{formatNumber(outlierSummary.flagged_by_one_method)}</strong>
                      </div>
                      <div>
                        <span>2 Methods</span>
                        <strong>{formatNumber(outlierSummary.flagged_by_two_methods)}</strong>
                      </div>
                      <div>
                        <span>All 3 Methods</span>
                        <strong>{formatNumber(outlierSummary.flagged_by_all_three_methods)}</strong>
                      </div>
                    </div>

                    <div className="eda-subtabs">
                      <button
                        className={`eda-subtab ${outlierMethodTab === 'iqr' ? 'active' : ''}`}
                        onClick={() => setOutlierMethodTab('iqr')}
                      >
                        IQR Per-Column ({iqrColumns.length})
                      </button>
                      <button
                        className={`eda-subtab ${outlierMethodTab === 'zscore' ? 'active' : ''}`}
                        onClick={() => setOutlierMethodTab('zscore')}
                      >
                        Z-Score Per-Column ({zscoreColumns.length})
                      </button>
                      <button
                        className={`eda-subtab ${outlierMethodTab === 'records' ? 'active' : ''}`}
                        onClick={() => setOutlierMethodTab('records')}
                      >
                        Sample Flagged Records ({sampleFlagged.length})
                      </button>
                    </div>

                    {outlierMethodTab === 'iqr' && (
                      iqrColumns.length > 0 ? (
                        <div className="eda-table-wrap">
                          <table className="eda-table">
                            <thead>
                              <tr>
                                <th>Column</th>
                                <th>Outliers</th>
                                <th>Outlier %</th>
                                <th>Lower Bound</th>
                                <th>Upper Bound</th>
                                <th>Q1</th>
                                <th>Q3</th>
                              </tr>
                            </thead>
                            <tbody>
                              {iqrColumns.map(([col, info]) => (
                                <tr key={col}>
                                  <td><strong>{col}</strong></td>
                                  <td>{formatNumber(info.outlier_count)}</td>
                                  <td>{formatNumber(info.outlier_percentage)}%</td>
                                  <td>{formatNumber(info.lower_bound)}</td>
                                  <td>{formatNumber(info.upper_bound)}</td>
                                  <td>{formatNumber(info.Q1)}</td>
                                  <td>{formatNumber(info.Q3)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <p className="eda-empty-note">No columns had outliers under the IQR rule.</p>
                      )
                    )}

                    {outlierMethodTab === 'zscore' && (
                      zscoreColumns.length > 0 ? (
                        <div className="eda-table-wrap">
                          <table className="eda-table">
                            <thead>
                              <tr>
                                <th>Column</th>
                                <th>Outliers</th>
                                <th>Outlier %</th>
                                <th>Threshold (|z|)</th>
                                <th>Mean</th>
                                <th>Std Dev</th>
                              </tr>
                            </thead>
                            <tbody>
                              {zscoreColumns.map(([col, info]) => (
                                <tr key={col}>
                                  <td><strong>{col}</strong></td>
                                  <td>{formatNumber(info.outlier_count)}</td>
                                  <td>{formatNumber(info.outlier_percentage)}%</td>
                                  <td>{formatNumber(info.threshold)}</td>
                                  <td>{formatNumber(info.mean)}</td>
                                  <td>{formatNumber(info.std_dev)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <p className="eda-empty-note">No columns had outliers beyond the Z-Score threshold.</p>
                      )
                    )}

                    {outlierMethodTab === 'records' && (
                      sampleFlagged.length > 0 ? (
                        <div className="eda-table-wrap">
                          <table className="eda-table">
                            <thead>
                              <tr>
                                {Object.keys(sampleFlagged[0]).map((key) => (
                                  <th key={key}>{key}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {sampleFlagged.slice(0, 15).map((row, idx) => (
                                <tr key={idx}>
                                  {Object.keys(sampleFlagged[0]).map((key) => (
                                    <td key={key}>
                                      {row[key] === null || row[key] === undefined
                                        ? '—'
                                        : typeof row[key] === 'number'
                                          ? formatNumber(row[key])
                                          : String(row[key])}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <p className="eda-empty-note">No outlier records were flagged.</p>
                      )
                    )}
                  </>
                ) : (
                  <p className="eda-empty-note">Outlier analysis is unavailable for this dataset.</p>
                )}
              </div>
            </div>
          )}

          {/* 5. CORRELATION ANALYSIS */}
          {showSection('correlations') && (
            <div className="eda-section">
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Correlation Matrix & Feature Pairs</h3>
                    <p>Pearson correlation coefficients across numerical features (click any cell to inspect)</p>
                  </div>
                  <span className="panel-symbol">⋈</span>
                </div>

                {correlationMatrix ? (
                  <div className="eda-corr-layout">
                    <div className="eda-table-wrap">
                      <table className="eda-corr-table">
                        <thead>
                          <tr>
                            <th>Feature</th>
                            {Object.keys(correlationMatrix).map((col) => (
                              <th key={col}>{col}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(correlationMatrix).map(([rowCol, rowValues]) => (
                            <tr key={rowCol}>
                              <th>{rowCol}</th>
                              {Object.keys(correlationMatrix).map((colKey) => {
                                const val = rowValues?.[colKey]
                                return (
                                  <td
                                    key={colKey}
                                    style={getCorrelationCellStyle(val)}
                                    onClick={() =>
                                      setSelectedCorrPair({
                                        rowCol,
                                        colKey,
                                        value: val,
                                      })
                                    }
                                    title={`${rowCol} vs ${colKey}: ${formatNumber(val)}`}
                                  >
                                    {val === null || val === undefined
                                      ? '—'
                                      : Number(val).toFixed(2)}
                                  </td>
                                )
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div className="eda-corr-sidebar">
                      {selectedCorrPair && (
                        <div className="eda-corr-selected">
                          <span>SELECTED PAIR</span>
                          <strong>
                            {selectedCorrPair.rowCol} × {selectedCorrPair.colKey}
                          </strong>
                          <p>Pearson r = {formatNumber(selectedCorrPair.value, 4)}</p>
                        </div>
                      )}

                      <h4 className="eda-subtitle">Strongest Pairs</h4>
                      <div className="eda-pair-list">
                        {correlationPairs.slice(0, 8).map((pair) => (
                          <div key={`${pair.colA}-${pair.colB}`} className="eda-pair-item">
                            <span>{pair.colA} ↔ {pair.colB}</span>
                            <strong
                              className={
                                pair.absValue >= 0.7
                                  ? 'eda-corr-strong'
                                  : ''
                              }
                            >
                              {pair.value.toFixed(2)}
                            </strong>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                ) : (
                  <p className="eda-empty-note">
                    At least two non-constant numerical columns are required for correlation analysis.
                  </p>
                )}
              </div>
            </div>
          )}

          {/* 6. INTERACTIVE CHARTS */}
          {showSection('charts') && (
            <div className="eda-section">
              <div className="eda-two-col">
                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Numerical Distribution Explorer</h3>
                      <p>Interactive histogram and five-number summary</p>
                    </div>
                    {numericalCols.length > 0 && (
                      <select
                        className="eda-select"
                        aria-label="Select numerical column"
                        value={activeNumCol}
                        onChange={(e) => setSelectedNumCol(e.target.value)}
                      >
                        {numericalCols.map((col) => (
                          <option key={col} value={col}>{col}</option>
                        ))}
                      </select>
                    )}
                  </div>

                  {activeNumCol ? (
                    <HistogramChart
                      columnName={activeNumCol}
                      stats={edaReport.numerical_analysis[activeNumCol]}
                    />
                  ) : (
                    <p className="eda-empty-note">No numerical columns available to chart.</p>
                  )}
                </div>

                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Categorical Top-10 Breakdown</h3>
                      <p>Interactive frequency distribution of top categories</p>
                    </div>
                    {categoricalCols.length > 0 && (
                      <select
                        className="eda-select"
                        aria-label="Select categorical column"
                        value={activeCatCol}
                        onChange={(e) => setSelectedCatCol(e.target.value)}
                      >
                        {categoricalCols.map((col) => (
                          <option key={col} value={col}>{col}</option>
                        ))}
                      </select>
                    )}
                  </div>

                  {activeCatCol ? (
                    <HorizontalBarChart
                      title={activeCatCol}
                      entries={Object.entries(
                        edaReport.categorical_analysis[activeCatCol]?.top_10_values || {}
                      )}
                      totalCount={totalRows}
                      barColor="#4d83d7"
                    />
                  ) : (
                    <p className="eda-empty-note">No categorical columns available to chart.</p>
                  )}
                </div>
              </div>

              <div className="eda-two-col">
                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Missing Values by Column</h3>
                      <p>Top columns ranked by missing record count</p>
                    </div>
                    <span className="panel-symbol">◔</span>
                  </div>

                  <HorizontalBarChart
                    title="Missing values"
                    entries={(missingAnalysis?.per_column || [])
                      .slice(0, 8)
                      .map((item) => [item.column, item.missing_count])}
                    totalCount={totalRows}
                    barColor="#c8873c"
                  />
                </div>

                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Outlier Method Agreement</h3>
                      <p>Rows grouped by number of detectors flagging them</p>
                    </div>
                    <span className="panel-symbol">◎</span>
                  </div>

                  {outlierSummary ? (
                    <HorizontalBarChart
                      title="Outlier agreement"
                      entries={[
                        ['Not flagged', outlierSummary.not_flagged || 0],
                        ['Flagged by 1 method', outlierSummary.flagged_by_one_method || 0],
                        ['Flagged by 2 methods', outlierSummary.flagged_by_two_methods || 0],
                        ['Flagged by all 3 methods', outlierSummary.flagged_by_all_three_methods || 0],
                      ]}
                      totalCount={outlierSummary.total_rows || totalRows}
                      barColor="#7657d6"
                    />
                  ) : (
                    <p className="eda-empty-note">No outlier summary available.</p>
                  )}
                </div>
              </div>

              {datetimeCols.length > 0 && activeDateCol && (
                <div className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Date/Time Distribution</h3>
                      <p>Record volume across years for {activeDateCol}</p>
                    </div>
                    <select
                      className="eda-select"
                      aria-label="Select datetime column"
                      value={activeDateCol}
                      onChange={(e) => setSelectedDateCol(e.target.value)}
                    >
                      {datetimeCols.map((col) => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>
                  </div>

                  <HorizontalBarChart
                    title={activeDateCol}
                    entries={Object.entries(
                      edaReport.datetime_analysis[activeDateCol]?.year_distribution || {}
                    )}
                    totalCount={edaReport.datetime_analysis[activeDateCol]?.valid_count || totalRows}
                    barColor="#279c78"
                  />
                </div>
              )}
            </div>
          )}

          {/* 7. AI-GENERATED & AUTOMATED INSIGHTS */}
          {showSection('insights') && (
            <div className="eda-section eda-two-col">
              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>AI-Generated EDA Insights</h3>
                    <p>Natural-language synthesis grounded in your EDA metrics</p>
                  </div>
                  <span className="ai-badge">✧ AI INSIGHTS</span>
                </div>

                {aiInsights?.status === 'available' ? (
                  <div className="eda-ai-content">
                    {aiInsights.executive_summary && (
                      <div className="eda-ai-summary">
                        <strong>Executive Summary</strong>
                        <p>{aiInsights.executive_summary}</p>
                      </div>
                    )}

                    {aiInsights.key_findings?.length > 0 && (
                      <div className="eda-ai-group">
                        <h4>Key Findings</h4>
                        <ul>
                          {aiInsights.key_findings.map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {aiInsights.data_quality_warnings?.length > 0 && (
                      <div className="eda-ai-group">
                        <h4>Data Quality Warnings</h4>
                        <ul>
                          {aiInsights.data_quality_warnings.map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {aiInsights.recommended_next_steps?.length > 0 && (
                      <div className="eda-ai-group">
                        <h4>Recommended Next Steps</h4>
                        <ul>
                          {aiInsights.recommended_next_steps.map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="eda-ai-fallback">
                    <p>
                      AI narrative synthesis is currently unavailable
                      {aiInsights?.reason ? ` (${aiInsights.reason})` : ''}.
                      Rule-based automated Python insights are shown alongside.
                    </p>
                  </div>
                )}
              </div>

              <div className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Automated Python Insights</h3>
                    <p>Deterministic findings from statistical, correlation, and outlier checks</p>
                  </div>
                  <span className="panel-symbol">✧</span>
                </div>

                <ul className="eda-insights-list">
                  {insights.map((insight, index) => (
                    <li key={index} className="eda-insight-item">
                      <span className="eda-insight-index">{index + 1}</span>
                      <span>{insight}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  )
}

export default AutomatedEdaPage
