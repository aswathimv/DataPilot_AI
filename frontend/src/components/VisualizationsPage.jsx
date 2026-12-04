
import React from 'react'

function VisualizationsPage({ dataset, edaReport }) {
  const report = edaReport

  const numerical = report?.numerical_analysis || {}
  const categorical = report?.categorical_analysis || {}
  const datetime = report?.datetime_analysis || {}

  // Backend currently returns the correlation matrix directly.
  // This also supports the alternative nested format.
  const correlationData = report?.correlation_analysis

  const correlationMatrix =
    correlationData?.correlation_matrix ??
    correlationData ??
    null

  const preview = dataset?.preview || []
  const numericalColumns = Object.keys(numerical)

  const formatNumber = (value) => {
    if (
      value === null ||
      value === undefined ||
      !Number.isFinite(Number(value))
    ) {
      return 'N/A'
    }

    return Number(value).toLocaleString(undefined, {
      maximumFractionDigits: 2,
    })
  }

  // ==========================================
  // SHARED CHART CARD
  // ==========================================

  const ChartCard = ({ title, subtitle, children }) => (
    <div className="visualization-card">
      <h3>{title}</h3>
      {subtitle && <p>{subtitle}</p>}
      {children}
    </div>
  )

  // ==========================================
  // BAR CHART
  // ==========================================

  const DistributionChart = ({ title, data }) => {
    const entries = Object.entries(data || {})
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, 10)

    const max = Math.max(
      ...entries.map(([, value]) => Number(value) || 0),
      1
    )

    return (
      <ChartCard title={title}>
        {entries.length === 0 ? (
          <p>No chart data available.</p>
        ) : (
          <div className="visualization-bars">
            {entries.map(([label, value]) => (
              <div className="visualization-bar-row" key={label}>
                <span
                  className="visualization-bar-label"
                  title={label}
                >
                  {label}
                </span>

                <div className="visualization-bar-track">
                  <div
                    className="visualization-bar-fill"
                    style={{
                      width: `${((Number(value) || 0) / max) * 100}%`,
                    }}
                  />
                </div>

                <span className="visualization-bar-value">
                  {formatNumber(value)}
                </span>
              </div>
            ))}
          </div>
        )}
      </ChartCard>
    )
  }

  // ==========================================
  // HISTOGRAM
  // ==========================================

  const HistogramChart = ({ title, histogram }) => {
    const counts = histogram?.counts || []
    const edges = histogram?.bin_edges || []

    const max = Math.max(
      ...counts.map(Number),
      1
    )

    return (
      <ChartCard title={title}>
        {counts.length === 0 ? (
          <p>No histogram data available.</p>
        ) : (
          <div className="histogram-chart">
            {counts.map((count, index) => (
              <div className="histogram-column" key={index}>
                <span className="histogram-count">
                  {formatNumber(count)}
                </span>

                <div className="histogram-bar-track">
                  <div
                    className="histogram-bar"
                    style={{
                      height: `${((Number(count) || 0) / max) * 100}%`,
                    }}
                  />
                </div>

                <span className="histogram-label">
                  {edges[index] !== undefined
                    ? formatNumber(edges[index])
                    : index + 1}
                </span>
              </div>
            ))}
          </div>
        )}
      </ChartCard>
    )
  }

  // ==========================================
  // SCATTERPLOT
  // ==========================================

  const ScatterPlot = ({ xColumn, yColumn }) => {
    const points = preview
      .map((row) => ({
        x: Number(row[xColumn]),
        y: Number(row[yColumn]),
      }))
      .filter(
        (point) =>
          Number.isFinite(point.x) &&
          Number.isFinite(point.y)
      )

    if (points.length === 0) {
      return (
        <ChartCard
          title={`${xColumn} vs ${yColumn}`}
          subtitle="Preview sample"
        >
          <p>No numeric preview values available.</p>
        </ChartCard>
      )
    }

    const minX = Math.min(...points.map((p) => p.x))
    const maxX = Math.max(...points.map((p) => p.x))
    const minY = Math.min(...points.map((p) => p.y))
    const maxY = Math.max(...points.map((p) => p.y))

    const rangeX = maxX - minX || 1
    const rangeY = maxY - minY || 1

    return (
      <ChartCard
        title={`${xColumn} vs ${yColumn}`}
        subtitle={`Scatterplot · ${points.length} preview rows`}
      >
        <div style={{ width: '100%', overflowX: 'auto' }}>
          <svg
            viewBox="0 0 520 320"
            role="img"
            aria-label={`Scatterplot of ${xColumn} against ${yColumn}`}
            style={{ width: '100%', minWidth: '280px' }}
          >
            <line
              x1="55"
              y1="20"
              x2="55"
              y2="265"
              stroke="#a9a3b8"
            />

            <line
              x1="55"
              y1="265"
              x2="495"
              y2="265"
              stroke="#a9a3b8"
            />

            {[0, 1, 2, 3, 4].map((tick) => {
              const y = 265 - tick * 55

              return (
                <g key={tick}>
                  <line
                    x1="55"
                    y1={y}
                    x2="495"
                    y2={y}
                    stroke="#ece9f2"
                  />

                  <text
                    x="45"
                    y={y + 4}
                    textAnchor="end"
                    fontSize="10"
                    fill="#777"
                  >
                    {formatNumber(minY + (rangeY * tick) / 4)}
                  </text>
                </g>
              )
            })}

            {points.map((point, index) => {
              const x =
                55 + ((point.x - minX) / rangeX) * 440

              const y =
                265 - ((point.y - minY) / rangeY) * 220

              return (
                <circle
                  key={index}
                  cx={x}
                  cy={y}
                  r="6"
                  fill="#8b72d6"
                  stroke="#fff"
                  strokeWidth="1.5"
                >
                  <title>
                    {xColumn}: {formatNumber(point.x)},
                    {' '}{yColumn}: {formatNumber(point.y)}
                  </title>
                </circle>
              )
            })}

            <text
              x="275"
              y="305"
              textAnchor="middle"
              fontSize="12"
              fill="#555"
            >
              {xColumn}
            </text>

            <text
              x="15"
              y="145"
              textAnchor="middle"
              fontSize="12"
              fill="#555"
              transform="rotate(-90 15 145)"
            >
              {yColumn}
            </text>
          </svg>
        </div>

        <p>
          X: {formatNumber(minX)} – {formatNumber(maxX)}
          {' | '}
          Y: {formatNumber(minY)} – {formatNumber(maxY)}
        </p>
      </ChartCard>
    )
  }

  // ==========================================
  // CORRELATION HEATMAP
  // ==========================================

  const CorrelationHeatmap = ({ matrix }) => {
    const rows = Object.keys(matrix || {})

    const columns = rows.length
      ? Object.keys(matrix[rows[0]] || {})
      : []

    if (!rows.length || !columns.length) {
      return (
        <ChartCard title="Correlation Heatmap">
          <p>Correlation data is not available.</p>
        </ChartCard>
      )
    }

    const getCellColor = (value) => {
      if (!Number.isFinite(value)) return '#f1f0f4'

      const intensity = Math.abs(value)

      if (value >= 0) {
        return `rgba(112, 82, 190, ${0.12 + intensity * 0.75})`
      }

      return `rgba(47, 130, 180, ${0.12 + intensity * 0.75})`
    }

    return (
      <ChartCard
        title="Correlation Heatmap"
        subtitle="Purple indicates positive correlation; blue indicates negative correlation."
      >
        <div className="correlation-table-wrapper">
          <table className="correlation-table">
            <thead>
              <tr>
                <th>Feature</th>

                {columns.map((column) => (
                  <th key={column}>{column}</th>
                ))}
              </tr>
            </thead>

            <tbody>
              {rows.map((row) => (
                <tr key={row}>
                  <th>{row}</th>

                  {columns.map((column) => {
                    // pandas DataFrame.to_dict() produces:
                    // matrix[column][row]
                    const rawValue = matrix[column]?.[row]

                    const value = Number(rawValue)

                    const valid =
                      rawValue !== null &&
                      rawValue !== undefined &&
                      Number.isFinite(value)

                    return (
                      <td
                        key={column}
                        title={
                          valid
                            ? `${row} vs ${column}: ${value.toFixed(3)}`
                            : 'Not available'
                        }
                        style={{
                          background: valid
                            ? getCellColor(value)
                            : '#f1f0f4',
                          color:
                            valid && Math.abs(value) > 0.65
                              ? '#fff'
                              : '#292333',
                          fontWeight: 600,
                          minWidth: '65px',
                        }}
                      >
                        {valid ? value.toFixed(2) : '—'}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>
    )
  }

  // ==========================================
  // BOX PLOT
  // ==========================================

  const BoxPlot = ({ column }) => {
    const values = preview
      .map((row) => Number(row[column]))
      .filter(Number.isFinite)
      .sort((a, b) => a - b)

    if (!values.length) {
      return (
        <ChartCard title={`${column} Box Plot`}>
          <p>No numeric preview values available.</p>
        </ChartCard>
      )
    }

    const percentile = (p) => {
      const position = (values.length - 1) * p
      const lower = Math.floor(position)
      const upper = Math.ceil(position)

      if (lower === upper) return values[lower]

      return (
        values[lower] +
        (values[upper] - values[lower]) *
          (position - lower)
      )
    }

    const min = values[0]
    const q1 = percentile(0.25)
    const median = percentile(0.5)
    const q3 = percentile(0.75)
    const max = values[values.length - 1]

    const range = max - min || 1

    const position = (value) =>
      5 + ((value - min) / range) * 90

    return (
      <ChartCard
        title={`${column} Box Plot`}
        subtitle={`Preview sample · ${values.length} values`}
      >
        <div style={{ padding: '28px 8px 12px' }}>
          <div
            style={{
              position: 'relative',
              height: '45px',
              margin: '15px 0',
            }}
          >
            <div
              style={{
                position: 'absolute',
                left: `${position(min)}%`,
                width: `${position(max) - position(min)}%`,
                top: '21px',
                height: '2px',
                background: '#8b72d6',
              }}
            />

            <div
              style={{
                position: 'absolute',
                left: `${position(q1)}%`,
                width: `${Math.max(position(q3) - position(q1), 1)}%`,
                top: '7px',
                height: '28px',
                background: '#e5ddfa',
                border: '2px solid #8b72d6',
                borderRadius: '4px',
              }}
            />

            <div
              style={{
                position: 'absolute',
                left: `${position(median)}%`,
                top: '5px',
                height: '32px',
                width: '2px',
                background: '#59419c',
              }}
            />

            {[min, max].map((value, index) => (
              <div
                key={index}
                style={{
                  position: 'absolute',
                  left: `${position(value)}%`,
                  top: '13px',
                  height: '16px',
                  width: '2px',
                  background: '#8b72d6',
                }}
              />
            ))}
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(5, 1fr)',
              gap: '6px',
              fontSize: '11px',
              textAlign: 'center',
            }}
          >
            {[
              ['Min', min],
              ['Q1', q1],
              ['Median', median],
              ['Q3', q3],
              ['Max', max],
            ].map(([label, value]) => (
              <div key={label}>
                <strong>{label}</strong>
                <div>{formatNumber(value)}</div>
              </div>
            ))}
          </div>
        </div>
      </ChartCard>
    )
  }

  // ==========================================
  // DATE LINE CHART
  // ==========================================

  const DateLineChart = ({ title, data }) => {
    const entries = Object.entries(data || {})
      .map(([label, value]) => ({
        label,
        value: Number(value),
      }))
      .filter((item) => Number.isFinite(item.value))

    if (!entries.length) {
      return (
        <ChartCard title={title}>
          <p>No date distribution data available.</p>
        </ChartCard>
      )
    }

    const max = Math.max(
      ...entries.map((item) => item.value),
      1
    )

    const width = 500
    const height = 220
    const padding = 35

    const points = entries.map((item, index) => {
      const x =
        entries.length === 1
          ? width / 2
          : padding +
            (index / (entries.length - 1)) *
              (width - padding * 2)

      const y =
        height -
        padding -
        (item.value / max) * (height - padding * 2)

      return { ...item, x, y }
    })

    const path = points
      .map((point, index) =>
        `${index === 0 ? 'M' : 'L'} ${point.x} ${point.y}`
      )
      .join(' ')

    return (
      <ChartCard title={title}>
        <div style={{ width: '100%', overflowX: 'auto' }}>
          <svg
            viewBox={`0 0 ${width} ${height}`}
            style={{ width: '100%', minWidth: '280px' }}
            role="img"
            aria-label={title}
          >
            {[0, 1, 2, 3, 4].map((tick) => {
              const y =
                height -
                padding -
                (tick / 4) * (height - padding * 2)

              return (
                <line
                  key={tick}
                  x1={padding}
                  x2={width - padding}
                  y1={y}
                  y2={y}
                  stroke="#ece9f2"
                />
              )
            })}

            <path
              d={path}
              fill="none"
              stroke="#8b72d6"
              strokeWidth="3"
              strokeLinejoin="round"
              strokeLinecap="round"
            />

            {points.map((point, index) => (
              <g key={index}>
                <circle
                  cx={point.x}
                  cy={point.y}
                  r="5"
                  fill="#8b72d6"
                >
                  <title>
                    {point.label}: {formatNumber(point.value)}
                  </title>
                </circle>

                <text
                  x={point.x}
                  y={height - 8}
                  fontSize="10"
                  fill="#777"
                  textAnchor="middle"
                >
                  {point.label}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </ChartCard>
    )
  }

  // ==========================================
  // EMPTY STATES
  // ==========================================

  if (!dataset) {
    return (
      <div className="visualizations-page">
        <div className="page-header">
          <div>
            <h1>Data Visualizations</h1>
            <p>Explore your dataset through interactive charts.</p>
          </div>
        </div>

        <div className="empty-state">
          <h3>No dataset uploaded</h3>
          <p>
            Upload a dataset to start exploring visualizations.
          </p>
        </div>
      </div>
    )
  }

  if (!report) {
    return (
      <div className="visualizations-page">
        <div className="page-header">
          <div>
            <h1>Data Visualizations</h1>
            <p>{dataset.filename}</p>
          </div>
        </div>

        <div className="empty-state">
          <h3>EDA report not available yet</h3>
          <p>
            Run Automated EDA first. Your charts will appear
            here after the analysis is complete.
          </p>
        </div>
      </div>
    )
  }

  // ==========================================
  // REPORT DATA
  // ==========================================

  const numericalEntries = Object.entries(numerical)
  const categoricalEntries = Object.entries(categorical)
  const datetimeEntries = Object.entries(datetime)

  const hasCorrelation =
    correlationMatrix !== null &&
    typeof correlationMatrix === 'object' &&
    !Array.isArray(correlationMatrix) &&
    Object.keys(correlationMatrix).length > 0

  // Generate every unique numerical-column pair.
  const scatterPairs = []

  for (let i = 0; i < numericalColumns.length; i++) {
    for (let j = i + 1; j < numericalColumns.length; j++) {
      scatterPairs.push({
        xColumn: numericalColumns[i],
        yColumn: numericalColumns[j],
      })
    }
  }

  const canScatter =
    scatterPairs.length > 0 &&
    preview.length > 0

  return (
    <div className="visualizations-page">

      {/* HEADER */}

      <div className="page-header">
        <div>
          <h1>Data Visualizations</h1>
          <p>
            Explore patterns and distributions in {dataset.filename}
          </p>
        </div>
      </div>

      {/* NUMERICAL DISTRIBUTIONS */}

      <div className="visualization-section">
        <h2>Numerical Distributions</h2>

        {numericalEntries.length === 0 ? (
          <p>No numerical columns found.</p>
        ) : (
          <div className="visualization-grid">
            {numericalEntries.map(([column, details]) => (
              <HistogramChart
                key={column}
                title={`${column} Distribution`}
                histogram={details.histogram}
              />
            ))}
          </div>
        )}
      </div>

      {/* SCATTERPLOTS */}

      <div className="visualization-section">
        <h2>Scatterplots</h2>

        <p>
          Explore relationships between numerical features.
        </p>

        {canScatter ? (
          <div className="visualization-grid">
            {scatterPairs.map(({ xColumn, yColumn }) => (
              <ScatterPlot
                key={`${xColumn}-${yColumn}`}
                xColumn={xColumn}
                yColumn={yColumn}
              />
            ))}
          </div>
        ) : (
          <p>
            At least two numerical columns and numeric preview
            values are required.
          </p>
        )}
      </div>

      {/* BOX PLOTS */}

      <div className="visualization-section">
        <h2>Box Plots</h2>

        <p>
          Compare the spread and quartiles of numerical columns.
        </p>

        {numericalEntries.length > 0 ? (
          <div className="visualization-grid">
            {numericalEntries.map(([column]) => (
              <BoxPlot key={column} column={column} />
            ))}
          </div>
        ) : (
          <p>No numerical columns found.</p>
        )}
      </div>

      {/* CATEGORICAL DISTRIBUTIONS */}

      <div className="visualization-section">
        <h2>Categorical Distributions</h2>

        {categoricalEntries.length === 0 ? (
          <p>No categorical columns found.</p>
        ) : (
          <div className="visualization-grid">
            {categoricalEntries.map(([column, details]) => (
              <DistributionChart
                key={column}
                title={`${column} - Top Categories`}
                data={details.top_10_values}
              />
            ))}
          </div>
        )}
      </div>

      {/* DATE TRENDS */}

      <div className="visualization-section">
        <h2>Date-Based Trends</h2>

        {datetimeEntries.length === 0 ? (
          <p>No datetime columns found.</p>
        ) : (
          <div className="visualization-grid">
            {datetimeEntries.map(([column, details]) => (
              <React.Fragment key={column}>
                <DateLineChart
                  title={`${column} - Monthly Trend`}
                  data={details.month_distribution}
                />

                <DateLineChart
                  title={`${column} - Yearly Trend`}
                  data={details.year_distribution}
                />

                <DistributionChart
                  title={`${column} - Weekday Distribution`}
                  data={details.weekday_distribution}
                />
              </React.Fragment>
            ))}
          </div>
        )}
      </div>

      {/* CORRELATION HEATMAP */}

      <div className="visualization-section">
        <h2>Feature Relationships</h2>

        {hasCorrelation ? (
          <CorrelationHeatmap matrix={correlationMatrix} />
        ) : (
          <p>
            Correlation data is not available. At least two
            non-constant numerical columns are required.
          </p>
        )}
      </div>

      {/* DATA LIMITATION NOTICE */}

      <div
        style={{
          marginTop: '24px',
          padding: '14px 18px',
          background: '#f4f0fc',
          borderRadius: '10px',
          color: '#594b79',
          fontSize: '13px',
        }}
      >
        <strong>Preview-based charts:</strong> Scatterplots and box
        plots currently use the uploaded dataset preview. Full-dataset
        versions require an additional backend chart-data endpoint.
      </div>

    </div>
  )
}

export default VisualizationsPage
