
import { useState } from 'react'

const API_BASE_URL = 'http://127.0.0.1:8000'

const styles = {
  panel: {
    background: '#fff',
    border: '1px solid #eeeaf3',
    borderRadius: '14px',
    padding: '22px',
    marginBottom: '20px',
  },
  button: {
    background: '#7652bd',
    color: '#fff',
    border: 'none',
    borderRadius: '9px',
    padding: '11px 17px',
    cursor: 'pointer',
    fontWeight: 600,
  },
  muted: {
    color: '#777184',
    fontSize: '13px',
  },
  input: {
    width: '100%',
    boxSizing: 'border-box',
    padding: '11px',
    border: '1px solid #ddd6e9',
    borderRadius: '8px',
    background: '#fff',
    marginTop: '7px',
  },
}

function formatValue(value) {
  if (value === null || value === undefined) return '—'

  if (typeof value === 'number') {
    return Number.isInteger(value)
      ? value.toLocaleString()
      : value.toFixed(4)
  }

  return String(value)
}

function formatComparisonScore(value, metric) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return '—'
  }

  const normalizedMetric = String(metric || '').toLowerCase()

  if (
    normalizedMetric.includes('f1') ||
    normalizedMetric.includes('accuracy') ||
    normalizedMetric.includes('precision') ||
    normalizedMetric.includes('recall')
  ) {
    return `${(Number(value) * 100).toFixed(2)}%`
  }

  return Number(value).toFixed(4)
}

function getRecommendations(report) {
  if (Array.isArray(report)) return report

  return (
    report?.recommended_targets ||
    report?.recommendations ||
    []
  )
}

function getFeatureImportance(result) {
  const source = result?.feature_importance

  if (Array.isArray(source)) {
    return source.map((item) => ({
      name: item.feature || item.feature_name || item.name || 'Feature',
      value: Number(item.importance ?? item.importance_score ?? item.score ?? 0),
      percentage: item.relative_importance_pct,
    }))
  }

  if (source && typeof source === 'object') {
    const values =
      source.feature_importance ||
      source.features ||
      source.importances ||
      source

    if (Array.isArray(values)) {
      return values.map((item) => ({
        name: item.feature || item.name || 'Feature',
        value: Number(item.importance ?? item.score ?? 0),
        percentage: item.relative_importance_pct,
      }))
    }

    if (values && typeof values === 'object') {
      return Object.entries(values)
        .filter(([, value]) => typeof value === 'number')
        .map(([name, value]) => ({ name, value }))
    }
  }

  return []
}

// Convert transformed pipeline names into readable labels.
function formatFeatureName(name) {
  return String(name || 'Feature')
    .replace(/^numerical__/, '')
    .replace(/^categorical__/, '')
    .replace(/^remainder__/, '')
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase())
}

function formatSignedValue(value) {
  const number = Number(value)

  if (!Number.isFinite(number)) return '—'

  return `${number > 0 ? '+' : ''}${number.toFixed(5)}`
}

function MachineLearningPage({ dataset, onModelTrained }) {
  const [recommendations, setRecommendations] = useState(null)
  const [selectedColumn, setSelectedColumn] = useState('')
  const [taskType, setTaskType] = useState('')
  const [confirmed, setConfirmed] = useState(false)

  const [testSize, setTestSize] = useState(0.2)
  const [cv, setCv] = useState(5)
  const [generateShap, setGenerateShap] = useState(true)

  const [trainingResult, setTrainingResult] = useState(null)

  const [predictionInput, setPredictionInput] = useState({})
  const [predictionResult, setPredictionResult] = useState(null)
  const [predicting, setPredicting] = useState(false)

  const [selectedShapSample, setSelectedShapSample] = useState(0)

  const [loadingRecommendations, setLoadingRecommendations] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const [training, setTraining] = useState(false)

  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')

  const datasetId = dataset?.dataset_id

  const request = async (path, options = {}) => {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers: {
        ...(options.body ? { 'Content-Type': 'application/json' } : {}),
        ...options.headers,
      },
    })

    const result = await response.json()

    if (!response.ok) {
      const detail =
        typeof result.detail === 'string'
          ? result.detail
          : JSON.stringify(result.detail || result)

      throw new Error(detail || 'Machine Learning request failed.')
    }

    return result
  }

  const loadRecommendations = async () => {
    if (!datasetId) {
      setError('Please upload a dataset first.')
      return
    }

    setLoadingRecommendations(true)
    setError('')
    setSuccess('')
    setRecommendations(null)
    setTrainingResult(null)
    setPredictionResult(null)
    setConfirmed(false)
    setSelectedColumn('')
    setTaskType('')
    setSelectedShapSample(0)

    try {
      const result = await request(
        `/ml/${datasetId}/recommendations`,
        { method: 'POST' }
      )

      const report =
        result.recommendations ||
        result.report ||
        result

      setRecommendations(report)

      const targets = getRecommendations(report)
      const primary = report.primary_recommendation || targets[0]

      if (primary) {
        const column =
          typeof primary === 'string'
            ? primary
            : primary.column ||
              primary.target_column ||
              primary.name ||
              ''

        const type =
          typeof primary === 'object'
            ? primary.task_type || primary.task || ''
            : ''

        setSelectedColumn(column)
        setTaskType(type)
      }

      setSuccess('Target recommendations generated successfully.')
    } catch (err) {
      setError(err.message)
    } finally {
      setLoadingRecommendations(false)
    }
  }

  const confirmTarget = async () => {
    if (!selectedColumn || !taskType) {
      setError('Select a target column and task type.')
      return
    }

    setConfirming(true)
    setError('')
    setSuccess('')

    try {
      await request(
        `/ml/${datasetId}/confirm`,
        {
          method: 'POST',
          body: JSON.stringify({
            selected_column: selectedColumn,
            task_type: taskType,
          }),
        }
      )

      setConfirmed(true)
      setTrainingResult(null)
      setPredictionResult(null)
      setSelectedShapSample(0)
      setSuccess(`Target "${selectedColumn}" confirmed.`)
    } catch (err) {
      setError(err.message)
    } finally {
      setConfirming(false)
    }
  }

  const trainModel = async () => {
    if (!confirmed) {
      setError('Please confirm your target column first.')
      return
    }

    setTraining(true)
    setError('')
    setSuccess('')
    setTrainingResult(null)
    setPredictionResult(null)
    setSelectedShapSample(0)

    try {
      const result = await request(
        `/ml/${datasetId}/train`,
        {
          method: 'POST',
          body: JSON.stringify({
            selected_column: selectedColumn,
            task_type: taskType,
            test_size: Number(testSize),
            cv: Number(cv),
            generate_shap: generateShap,
            save_model: true,
          }),
        }
      )

      setTrainingResult(result)

      const featureColumns =
        result?.preprocessing?.feature_columns || []

      const initialInputs = Object.fromEntries(
        featureColumns.map((column) => [column, ''])
      )

      setPredictionInput(initialInputs)

      setSuccess('Model training and evaluation completed.')
      onModelTrained?.(datasetId)
    } catch (err) {
      setError(err.message)
    } finally {
      setTraining(false)
    }
  }

  const updatePredictionInput = (column, value) => {
    setPredictionInput((previous) => ({
      ...previous,
      [column]: value,
    }))

    setPredictionResult(null)
    setError('')
  }

  const predict = async () => {
    const featureColumns =
      trainingResult?.preprocessing?.feature_columns || []

    if (featureColumns.length === 0) {
      setError('No model feature columns were found.')
      return
    }

    const missingFields = featureColumns.filter(
      (column) =>
        predictionInput[column] === undefined ||
        String(predictionInput[column]).trim() === ''
    )

    if (missingFields.length > 0) {
      setError(`Please enter values for: ${missingFields.join(', ')}`)
      return
    }

    const row = {}

    featureColumns.forEach((column) => {
      const value = String(predictionInput[column]).trim()
      const numericValue = Number(value)

      row[column] =
        value !== '' && Number.isFinite(numericValue)
          ? numericValue
          : value
    })

    setPredicting(true)
    setError('')
    setPredictionResult(null)
    setSuccess('')

    try {
      const result = await request(
        `/ml/${datasetId}/predict`,
        {
          method: 'POST',
          body: JSON.stringify({
            rows: [row],
            include_probabilities: true,
          }),
        }
      )

      setPredictionResult(result)
      setSuccess('Prediction generated successfully.')
    } catch (err) {
      setError(err.message)
    } finally {
      setPredicting(false)
    }
  }

  const targets = getRecommendations(recommendations)
  const importance = getFeatureImportance(trainingResult)

  const trainingInfo = trainingResult?.training || {}
  const evaluation = trainingResult?.evaluation || {}
  const preprocessing = trainingResult?.preprocessing || {}
  const modelSaving = trainingResult?.model_saving || {}

  const bestModel =
    trainingInfo.best_model ||
    trainingInfo.best_model_name ||
    trainingResult?.model_name ||
    'Trained model'

  const comparison =
    trainingInfo.comparison_results ||
    trainingResult?.comparison_results ||
    []

  const confusionMatrix =
    evaluation.confusion_matrix ||
    evaluation.confusionMatrix

  const featureColumns = preprocessing.feature_columns || []

  // SHAP response data
  const shapExplanation = trainingResult?.shap_explanation || {}

  const globalShapImportance =
    shapExplanation.global_feature_importance || []

  const individualExplanations =
    shapExplanation.individual_explanations || []

  const currentShapSample =
    individualExplanations[selectedShapSample] || null

  const predictedClass =
    currentShapSample?.predicted_class !== undefined
      ? String(currentShapSample.predicted_class)
      : ''

  const classProbabilities =
    currentShapSample?.class_probabilities || {}

  // Read SHAP contributions for the predicted class.
  const shapContributions = (currentShapSample?.features || [])
    .map((feature) => {
      const contribution =
        feature.shap_contribution?.[predictedClass]

      return {
        name: feature.feature,
        label: formatFeatureName(feature.feature),
        value: Number(contribution ?? 0),
        transformedValue: feature.transformed_value,
      }
    })
    .filter((feature) => Number.isFinite(feature.value))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))

  const maximumShapContribution = Math.max(
    ...shapContributions.map((item) => Math.abs(item.value)),
    0.000001
  )

  const positiveContributions = shapContributions.filter(
    (item) => item.value > 0
  )

  const negativeContributions = shapContributions.filter(
    (item) => item.value < 0
  )

  if (!dataset) {
    return (
      <section style={styles.panel}>
        <h3>Machine Learning</h3>
        <p style={styles.muted}>
          Upload a dataset before starting your machine learning workflow.
        </p>
      </section>
    )
  }

  return (
    <section>
      <div style={styles.panel}>
        <div style={{
          display: 'flex',
          justifyContent: 'space-between',
          gap: '16px',
          flexWrap: 'wrap',
          alignItems: 'center',
        }}>
          <div>
            <h2 style={{ margin: '0 0 7px' }}>
              Machine Learning Workspace
            </h2>
            <p style={styles.muted}>
              Dataset: {dataset.filename}
            </p>
          </div>

          <button
            style={styles.button}
            onClick={loadRecommendations}
            disabled={loadingRecommendations}
          >
            {loadingRecommendations
              ? 'Analyzing dataset...'
              : '✧ Recommend ML Targets'}
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          style={{
            background: '#fff1f0',
            color: '#b42318',
            border: '1px solid #fecdca',
            borderRadius: '10px',
            padding: '13px',
            marginBottom: '16px',
          }}
        >
          {error}
        </div>
      )}

      {success && (
        <div
          role="status"
          style={{
            background: '#ecfdf3',
            color: '#067647',
            border: '1px solid #abefc6',
            borderRadius: '10px',
            padding: '13px',
            marginBottom: '16px',
          }}
        >
          {success}
        </div>
      )}

      {recommendations && (
        <div style={styles.panel}>
          <h3>1. Recommended Target Columns</h3>
          <p style={styles.muted}>
            Choose what you want your model to predict. Recommendations
            are suggestions and require your confirmation.
          </p>

          {targets.length > 0 ? (
            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
              gap: '12px',
              marginTop: '16px',
            }}>
              {targets.map((target, index) => {
                const column =
                  typeof target === 'string'
                    ? target
                    : target.column ||
                      target.target_column ||
                      target.name ||
                      `Target ${index + 1}`

                const type =
                  typeof target === 'object'
                    ? target.task_type || target.task || 'Not specified'
                    : 'Not specified'

                const confidence =
                  typeof target === 'object'
                    ? target.confidence || ''
                    : ''

                const isSelected = selectedColumn === column

                return (
                  <button
                    key={`${column}-${index}`}
                    type="button"
                    onClick={() => {
                      setSelectedColumn(column)
                      setTaskType(
                        typeof target === 'object'
                          ? target.task_type || target.task || ''
                          : ''
                      )
                      setConfirmed(false)
                      setTrainingResult(null)
                      setPredictionResult(null)
                      setSelectedShapSample(0)
                    }}
                    style={{
                      textAlign: 'left',
                      padding: '15px',
                      borderRadius: '11px',
                      border: isSelected
                        ? '2px solid #7652bd'
                        : '1px solid #e8e2f0',
                      background: isSelected ? '#f8f5ff' : '#fff',
                      cursor: 'pointer',
                    }}
                  >
                    <strong style={{ color: '#42345f' }}>
                      {column}
                    </strong>
                    <p style={{
                      ...styles.muted,
                      marginBottom: 0,
                    }}>
                      {type}
                      {confidence ? ` · ${confidence} confidence` : ''}
                    </p>
                  </button>
                )
              })}
            </div>
          ) : (
            <p style={styles.muted}>
              No target recommendations were returned.
            </p>
          )}

          <div style={{ marginTop: '20px' }}>
            <label style={{ display: 'block', fontWeight: 600 }}>
              Selected target column
            </label>

            <select
              value={selectedColumn}
              onChange={(event) => {
                setSelectedColumn(event.target.value)
                setConfirmed(false)
                setTrainingResult(null)
                setPredictionResult(null)
                setSelectedShapSample(0)
              }}
              style={styles.input}
            >
              <option value="">Choose a column</option>
              {(dataset.columns || []).map((column) => (
                <option key={column} value={column}>
                  {column}
                </option>
              ))}
            </select>
          </div>

          <div style={{ marginTop: '15px' }}>
            <label style={{ display: 'block', fontWeight: 600 }}>
              Machine learning task
            </label>

            <select
              value={taskType}
              onChange={(event) => {
                setTaskType(event.target.value)
                setConfirmed(false)
                setTrainingResult(null)
                setPredictionResult(null)
                setSelectedShapSample(0)
              }}
              style={styles.input}
            >
              <option value="">Choose task type</option>
              <option value="binary_classification">
                Binary classification
              </option>
              <option value="multiclass_classification">
                Multiclass classification
              </option>
              <option value="regression">
                Regression
              </option>
            </select>
          </div>

          <div style={{ marginTop: '18px' }}>
            <button
              style={styles.button}
              onClick={confirmTarget}
              disabled={confirming || !selectedColumn || !taskType}
            >
              {confirming ? 'Confirming...' : '✓ Confirm Target'}
            </button>

            {confirmed && (
              <span style={{
                color: '#067647',
                marginLeft: '12px',
                fontSize: '13px',
              }}>
                Target confirmed
              </span>
            )}
          </div>
        </div>
      )}

      {confirmed && (
        <div style={styles.panel}>
          <h3>2. Training Configuration</h3>
          <p style={styles.muted}>
            Configure the train/test split and cross-validation.
          </p>

          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))',
            gap: '18px',
            marginTop: '18px',
          }}>
            <label>
              <strong>Test size</strong>
              <select
                value={testSize}
                onChange={(event) => setTestSize(event.target.value)}
                style={styles.input}
              >
                <option value="0.2">20%</option>
                <option value="0.25">25%</option>
                <option value="0.3">30%</option>
              </select>
            </label>

            <label>
              <strong>Cross-validation folds</strong>
              <select
                value={cv}
                onChange={(event) => setCv(event.target.value)}
                style={styles.input}
              >
                <option value="3">3 folds</option>
                <option value="5">5 folds</option>
                <option value="10">10 folds</option>
              </select>
            </label>
          </div>

          <label style={{
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            marginTop: '18px',
            fontSize: '14px',
          }}>
            <input
              type="checkbox"
              checked={generateShap}
              onChange={(event) => setGenerateShap(event.target.checked)}
            />
            Generate SHAP explanations
          </label>

          <button
            style={{ ...styles.button, marginTop: '20px' }}
            onClick={trainModel}
            disabled={training}
          >
            {training ? 'Training models...' : '⌘ Train and Evaluate Models'}
          </button>

          {training && (
            <p style={styles.muted}>
              Training and evaluation may take a little time,
              especially when SHAP explanations are enabled.
            </p>
          )}
        </div>
      )}

      {trainingResult && (
        <>
          <div style={styles.panel}>
            <h3>3. Model Performance</h3>

            <div style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
              gap: '13px',
              marginTop: '16px',
            }}>
              {[
                ['Best model', bestModel],
                ['Accuracy', evaluation.accuracy],
                ['Weighted F1', evaluation.f1_weighted],
                ['R² score', evaluation.r2],
                ['MAE', evaluation.mae],
                ['RMSE', evaluation.rmse],
              ]
                .filter(([, value]) => value !== undefined)
                .map(([label, value]) => (
                  <div
                    key={label}
                    style={{
                      background: '#faf9fc',
                      border: '1px solid #eeeaf3',
                      padding: '15px',
                      borderRadius: '10px',
                    }}
                  >
                    <p style={styles.muted}>{label}</p>
                    <strong style={{
                      color: '#51406f',
                      fontSize: '18px',
                    }}>
                      {formatValue(value)}
                    </strong>
                  </div>
                ))}
            </div>

            <p style={styles.muted}>
              Training rows: {formatValue(preprocessing.train_rows)}
              {' · '}
              Test rows: {formatValue(preprocessing.test_rows)}
            </p>
          </div>

          {comparison.length > 0 && (
            <div style={styles.panel}>
              <h3>Model Comparison</h3>
              <p style={styles.muted}>
                Cross-validation performance across candidate models.
              </p>

              <div style={{ overflowX: 'auto' }}>
                <table style={{
                  width: '100%',
                  borderCollapse: 'collapse',
                  textAlign: 'left',
                  fontSize: '13px',
                }}>
                  <thead>
                    <tr>
                      {['Model', 'CV Score', 'CV Std. Dev.', 'Metric'].map((heading) => (
                        <th
                          key={heading}
                          style={{
                            padding: '12px',
                            background: '#f5f3ff',
                          }}
                        >
                          {heading}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {comparison.map((item, index) => {
                      const score =
                        item.mean_cv_score ??
                        item.mean_score ??
                        item.score ??
                        item.cv_score ??
                        item.mean_rmse

                      const standardDeviation =
                        item.std_cv_score ??
                        item.std_score ??
                        item.cv_std

                      const metric =
                        item.metric ||
                        item.scoring ||
                        trainingInfo.selection_metric ||
                        '—'

                      const modelName =
                        item.model_name || item.model || item.name || '—'

                      return (
                        <tr
                          key={modelName + index}
                          style={{
                            borderBottom: '1px solid #eeeaf3',
                            background: modelName === bestModel ? '#faf8ff' : '#fff',
                          }}
                        >
                          <td style={{ padding: '13px 12px', fontWeight: 600 }}>
                            {modelName}
                            {modelName === bestModel && (
                              <span style={{
                                marginLeft: '8px',
                                color: '#7652bd',
                                fontSize: '11px',
                              }}>
                                Best
                              </span>
                            )}
                          </td>
                          <td style={{
                            padding: '13px 12px',
                            color: '#51406f',
                            fontWeight: 700,
                          }}>
                            {formatComparisonScore(score, metric)}
                          </td>
                          <td style={{ padding: '13px 12px' }}>
                            {standardDeviation === undefined
                              ? '—'
                              : formatComparisonScore(standardDeviation, metric)}
                          </td>
                          <td style={{ padding: '13px 12px' }}>
                            {metric}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              <p style={{ ...styles.muted, marginTop: '12px' }}>
                CV Score is the mean cross-validation score. CV Std. Dev.
                indicates variation across folds.
              </p>
            </div>
          )}

          {confusionMatrix && (
            <div style={styles.panel}>
              <h3>Confusion Matrix</h3>
              <p style={styles.muted}>
                Classification results on the test data.
              </p>

              <div style={{ overflowX: 'auto' }}>
                <table style={{
                  borderCollapse: 'collapse',
                  marginTop: '12px',
                }}>
                  <tbody>
                    {confusionMatrix.map((row, rowIndex) => (
                      <tr key={rowIndex}>
                        {row.map((value, colIndex) => (
                          <td
                            key={colIndex}
                            style={{
                              padding: '18px 25px',
                              textAlign: 'center',
                              border: '1px solid #e8e2f0',
                              background: '#f8f5ff',
                              fontWeight: 700,
                            }}
                          >
                            {formatValue(value)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {importance.length > 0 && (
            <div style={styles.panel}>
              <h3>Feature Importance</h3>
              <p style={styles.muted}>
                Features ranked by their contribution to the trained model.
              </p>

              {importance
                .slice()
                .sort((a, b) => b.value - a.value)
                .map((item) => {
                  const maximum = Math.max(
                    ...importance.map((feature) => feature.value),
                    0.000001
                  )

                  return (
                    <div key={item.name} style={{ marginTop: '17px' }}>
                      <div style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        gap: '12px',
                        fontSize: '13px',
                        marginBottom: '6px',
                      }}>
                        <strong>{item.name}</strong>
                        <span>
                          {item.percentage !== undefined
                            ? `${Number(item.percentage).toFixed(2)}%`
                            : formatValue(item.value)}
                        </span>
                      </div>

                      <div style={{
                        height: '9px',
                        background: '#eeeaf5',
                        borderRadius: '20px',
                        overflow: 'hidden',
                      }}>
                        <div style={{
                          height: '100%',
                          width: `${Math.max(0, item.value / maximum * 100)}%`,
                          background: '#8b6bc5',
                          borderRadius: '20px',
                        }} />
                      </div>
                    </div>
                  )
                })}
            </div>
          )}

          {/* Interactive SHAP Explainability */}
          {trainingResult.shap_explanation && (
            <div style={styles.panel}>
              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '12px',
              }}>
                <div>
                  <h3 style={{ marginBottom: '6px' }}>
                    4. SHAP Explainability
                  </h3>
                  <p style={styles.muted}>
                    Understand which features influence the model's predictions.
                  </p>
                </div>

                <span style={{
                  padding: '7px 11px',
                  borderRadius: '20px',
                  background: '#f3edff',
                  color: '#6941a5',
                  fontSize: '12px',
                  fontWeight: 600,
                }}>
                  {shapExplanation.explainer || 'SHAP'}
                </span>
              </div>

              {/* Global importance */}
              {globalShapImportance.length > 0 && (
                <div style={{ marginTop: '25px' }}>
                  <h4>Global Feature Importance</h4>
                  <p style={styles.muted}>
                    Overall feature influence across the explained samples.
                    Higher percentages indicate greater average absolute SHAP contribution.
                  </p>

                  {globalShapImportance.map((item, index) => {
                    const percentage = Number(item.importance_percentage || 0)

                    return (
                      <div
                        key={item.feature || index}
                        style={{ marginTop: '18px' }}
                      >
                        <div style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          gap: '12px',
                          marginBottom: '7px',
                          fontSize: '13px',
                        }}>
                          <strong>
                            {formatFeatureName(item.feature)}
                          </strong>
                          <strong style={{ color: '#7652bd' }}>
                            {percentage.toFixed(2)}%
                          </strong>
                        </div>

                        <div style={{
                          height: '11px',
                          background: '#eeeaf5',
                          borderRadius: '20px',
                          overflow: 'hidden',
                        }}>
                          <div style={{
                            height: '100%',
                            width: `${Math.max(0, Math.min(100, percentage))}%`,
                            background: 'linear-gradient(90deg, #a78bda, #7652bd)',
                            borderRadius: '20px',
                            transition: 'width 0.3s ease',
                          }} />
                        </div>

                        <p style={{
                          ...styles.muted,
                          margin: '5px 0 0',
                          fontSize: '11px',
                        }}>
                          Mean absolute SHAP: {formatValue(Number(item.mean_absolute_shap))}
                        </p>
                      </div>
                    )
                  })}
                </div>
              )}

              {/* Individual sample selector */}
              {individualExplanations.length > 0 && (
                <div style={{
                  marginTop: '30px',
                  paddingTop: '22px',
                  borderTop: '1px solid #eeeaf3',
                }}>
                  <h4>Individual Prediction Explanation</h4>
                  <p style={styles.muted}>
                    Select an explained sample to inspect the features
                    influencing that individual prediction.
                  </p>

                  <label style={{
                    display: 'block',
                    fontWeight: 600,
                    fontSize: '13px',
                    marginTop: '16px',
                  }}>
                    Select sample
                  </label>

                  <select
                    value={selectedShapSample}
                    onChange={(event) =>
                      setSelectedShapSample(Number(event.target.value))
                    }
                    style={{
                      ...styles.input,
                      maxWidth: '300px',
                    }}
                  >
                    {individualExplanations.map((sample, index) => (
                      <option key={index} value={index}>
                        Sample {index + 1} — Predicted class {sample.predicted_class}
                      </option>
                    ))}
                  </select>

                  {currentShapSample && (
                    <>
                      {/* Prediction summary */}
                      <div style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))',
                        gap: '12px',
                        marginTop: '20px',
                      }}>
                        <div style={{
                          padding: '16px',
                          background: '#f8f5ff',
                          border: '1px solid #e8def8',
                          borderRadius: '10px',
                        }}>
                          <p style={styles.muted}>Predicted class</p>
                          <strong style={{
                            color: '#6941a5',
                            fontSize: '24px',
                          }}>
                            {predictedClass}
                          </strong>
                        </div>

                        <div style={{
                          padding: '16px',
                          background: '#faf9fc',
                          border: '1px solid #eeeaf3',
                          borderRadius: '10px',
                        }}>
                          <p style={styles.muted}>Explained sample</p>
                          <strong style={{
                            color: '#51406f',
                            fontSize: '24px',
                          }}>
                            {selectedShapSample + 1}
                            <span style={{ fontSize: '13px', fontWeight: 400 }}>
                              {' '}/ {individualExplanations.length}
                            </span>
                          </strong>
                        </div>
                      </div>

                      {/* Class probabilities */}
                      {Object.keys(classProbabilities).length > 0 && (
                        <div style={{ marginTop: '24px' }}>
                          <h4>Class Probabilities</h4>

                          {Object.entries(classProbabilities).map(([label, probability]) => {
                            const percentage = Number(probability) * 100
                            const isPredicted = label === predictedClass

                            return (
                              <div key={label} style={{ marginTop: '14px' }}>
                                <div style={{
                                  display: 'flex',
                                  justifyContent: 'space-between',
                                  gap: '12px',
                                  fontSize: '13px',
                                  marginBottom: '6px',
                                }}>
                                  <strong>
                                    Class {label}
                                    {isPredicted ? ' · Predicted' : ''}
                                  </strong>
                                  <strong>
                                    {percentage.toFixed(2)}%
                                  </strong>
                                </div>

                                <div style={{
                                  height: '10px',
                                  background: '#eeeaf5',
                                  borderRadius: '20px',
                                  overflow: 'hidden',
                                }}>
                                  <div style={{
                                    height: '100%',
                                    width: `${Math.max(0, Math.min(100, percentage))}%`,
                                    background: isPredicted ? '#7652bd' : '#b8a5d8',
                                    borderRadius: '20px',
                                  }} />
                                </div>
                              </div>
                            )
                          })}
                        </div>
                      )}

                      {/* Contribution explanation */}
                      <div style={{ marginTop: '28px' }}>
                        <h4>Feature Contributions</h4>
                        <p style={styles.muted}>
                          These values show how each feature shifts the model output
                          for the predicted class relative to its baseline.
                        </p>

                        <div style={{
                          display: 'flex',
                          flexWrap: 'wrap',
                          gap: '15px',
                          fontSize: '12px',
                          margin: '15px 0 20px',
                        }}>
                          <span style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: '6px',
                          }}>
                            <span style={{
                              width: '10px',
                              height: '10px',
                              borderRadius: '3px',
                              background: '#24966d',
                            }} />
                            Positive contribution
                          </span>

                          <span style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: '6px',
                          }}>
                            <span style={{
                              width: '10px',
                              height: '10px',
                              borderRadius: '3px',
                              background: '#d97770',
                            }} />
                            Negative contribution
                          </span>
                        </div>

                        {shapContributions.map((item) => {
                          const isPositive = item.value >= 0
                          const barWidth =
                            Math.abs(item.value) / maximumShapContribution * 100

                          return (
                            <div
                              key={item.name}
                              style={{
                                marginBottom: '19px',
                                paddingBottom: '12px',
                                borderBottom: '1px solid #f0edf4',
                              }}
                            >
                              <div style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                gap: '12px',
                                alignItems: 'center',
                                fontSize: '13px',
                                marginBottom: '9px',
                              }}>
                                <strong>{item.label}</strong>
                                <strong style={{
                                  color: isPositive ? '#16845d' : '#c35f59',
                                  whiteSpace: 'nowrap',
                                }}>
                                  {formatSignedValue(item.value)}
                                </strong>
                              </div>

                              <div style={{
                                display: 'grid',
                                gridTemplateColumns: '1fr 1fr',
                                height: '13px',
                                background: '#f2eff6',
                                borderRadius: '20px',
                                overflow: 'hidden',
                              }}>
                                <div style={{
                                  display: 'flex',
                                  justifyContent: 'flex-end',
                                  borderRight: '1px solid #d8d0e2',
                                }}>
                                  {!isPositive && (
                                    <div style={{
                                      height: '100%',
                                      width: `${barWidth}%`,
                                      background: '#d97770',
                                      borderRadius: '20px 0 0 20px',
                                    }} />
                                  )}
                                </div>

                                <div style={{
                                  display: 'flex',
                                  justifyContent: 'flex-start',
                                }}>
                                  {isPositive && (
                                    <div style={{
                                      height: '100%',
                                      width: `${barWidth}%`,
                                      background: '#24966d',
                                      borderRadius: '0 20px 20px 0',
                                    }} />
                                  )}
                                </div>
                              </div>

                              <p style={{
                                ...styles.muted,
                                fontSize: '11px',
                                margin: '6px 0 0',
                              }}>
                                Transformed feature value: {formatValue(item.transformedValue)}
                              </p>
                            </div>
                          )
                        })}
                      </div>

                      {/* Plain-language interpretation */}
                      <div style={{
                        marginTop: '22px',
                        padding: '17px',
                        background: '#faf8ff',
                        border: '1px solid #e8def8',
                        borderRadius: '10px',
                      }}>
                        <h4 style={{ marginTop: 0 }}>
                          What influenced this prediction?
                        </h4>

                        <p style={{
                          fontSize: '13px',
                          lineHeight: 1.7,
                          color: '#51406f',
                        }}>
                          The model predicted class <strong>{predictedClass}</strong>.
                          {' '}

                          {positiveContributions.length > 0 ? (
                            <>
                              Features pushing the model output towards this class
                              include{' '}
                              <strong>
                                {positiveContributions
                                  .slice(0, 3)
                                  .map((item) => item.label)
                                  .join(', ')}
                              </strong>.
                            </>
                          ) : (
                            'No positive feature contributions were identified for this class.'
                          )}

                          {' '}

                          {negativeContributions.length > 0 ? (
                            <>
                              Features pushing the output away from this class
                              include{' '}
                              <strong>
                                {negativeContributions
                                  .slice(0, 3)
                                  .map((item) => item.label)
                                  .join(', ')}
                              </strong>.
                            </>
                          ) : (
                            'No negative feature contributions were identified for this class.'
                          )}
                        </p>

                        <p style={{
                          ...styles.muted,
                          marginBottom: 0,
                          lineHeight: 1.6,
                        }}>
                          SHAP explains the model's behavior, not cause and effect.
                          Feature values shown here are transformed values from the
                          model's preprocessing pipeline.
                        </p>
                      </div>
                    </>
                  )}
                </div>
              )}

              {individualExplanations.length === 0 &&
                globalShapImportance.length === 0 && (
                  <p style={styles.muted}>
                    No SHAP explanation data was returned.
                  </p>
                )}

              <p style={{
                ...styles.muted,
                marginTop: '22px',
                paddingTop: '12px',
                borderTop: '1px solid #eeeaf3',
              }}>
                Explainer: {shapExplanation.explainer || '—'}
                {' · '}
                Explained samples: {formatValue(shapExplanation.explained_samples)}
              </p>
            </div>
          )}

          <div style={styles.panel}>
            <h3>Model Saving</h3>
            <p style={styles.muted}>
              {modelSaving.success
                ? 'The trained model was saved successfully.'
                : 'Check the backend response for model-saving details.'}
            </p>

            <pre style={{
              whiteSpace: 'pre-wrap',
              overflowWrap: 'anywhere',
              fontSize: '12px',
            }}>
              {JSON.stringify(modelSaving, null, 2)}
            </pre>
          </div>

          {/* Prediction interface */}
          <div style={styles.panel}>
            <h3>5. Make a Prediction</h3>
            <p style={styles.muted}>
              Enter values for the model features below. The trained model
              will use these values to generate a prediction.
            </p>

            {featureColumns.length > 0 ? (
              <>
                <div style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                  gap: '16px',
                  marginTop: '18px',
                }}>
                  {featureColumns.map((column) => (
                    <label key={column}>
                      <strong style={{ fontSize: '13px' }}>
                        {column}
                      </strong>
                      <input
                        type="text"
                        value={predictionInput[column] ?? ''}
                        onChange={(event) =>
                          updatePredictionInput(column, event.target.value)
                        }
                        placeholder={`Enter ${column}`}
                        style={styles.input}
                      />
                    </label>
                  ))}
                </div>

                <button
                  style={{ ...styles.button, marginTop: '20px' }}
                  onClick={predict}
                  disabled={predicting}
                >
                  {predicting ? 'Generating prediction...' : '✧ Predict'}
                </button>

                {predictionResult && (
                  <div style={{
                    marginTop: '22px',
                    padding: '18px',
                    border: '1px solid #e5def3',
                    borderRadius: '11px',
                    background: '#faf9ff',
                  }}>
                    <h4 style={{ marginTop: 0 }}>
                      Prediction Result
                    </h4>

                    <p style={styles.muted}>
                      Model: {predictionResult.model_name || bestModel}
                    </p>

                    <div style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))',
                      gap: '12px',
                    }}>
                      {(predictionResult.predictions || []).map((value, index) => (
                        <div
                          key={index}
                          style={{
                            background: '#fff',
                            border: '1px solid #eeeaf3',
                            padding: '15px',
                            borderRadius: '9px',
                          }}
                        >
                          <p style={styles.muted}>
                            Predicted {selectedColumn}
                            {predictionResult.predictions.length > 1
                              ? ` · Row ${index + 1}`
                              : ''}
                          </p>
                          <strong style={{
                            color: '#7652bd',
                            fontSize: '22px',
                          }}>
                            {formatValue(value)}
                          </strong>
                        </div>
                      ))}
                    </div>

                    {Array.isArray(predictionResult.class_probabilities) && (
                      <div style={{ marginTop: '18px' }}>
                        <h4>Class Probabilities</h4>

                        {predictionResult.class_probabilities.map((probabilities, rowIndex) => (
                          <div key={rowIndex} style={{ marginBottom: '15px' }}>
                            {probabilities.map((probability, classIndex) => {
                              const label =
                                predictionResult.class_labels?.[classIndex] ??
                                classIndex

                              return (
                                <div key={classIndex} style={{ marginTop: '10px' }}>
                                  <div style={{
                                    display: 'flex',
                                    justifyContent: 'space-between',
                                    fontSize: '13px',
                                    marginBottom: '5px',
                                  }}>
                                    <strong>Class {label}</strong>
                                    <span>
                                      {(Number(probability) * 100).toFixed(2)}%
                                    </span>
                                  </div>

                                  <div style={{
                                    height: '9px',
                                    background: '#eeeaf5',
                                    borderRadius: '20px',
                                    overflow: 'hidden',
                                  }}>
                                    <div style={{
                                      height: '100%',
                                      width: `${Math.max(0, Math.min(100, Number(probability) * 100))}%`,
                                      background: '#8b6bc5',
                                      borderRadius: '20px',
                                    }} />
                                  </div>
                                </div>
                              )
                            })}
                          </div>
                        ))}
                      </div>
                    )}

                    {predictionResult.input_validation && (
                      <div style={{ marginTop: '18px' }}>
                        <h4>Input Validation</h4>
                        <p style={styles.muted}>
                          Status: {predictionResult.input_validation.status || '—'}
                          {' · '}
                          Rows: {formatValue(predictionResult.input_validation.row_count)}
                          {' · '}
                          Features: {formatValue(predictionResult.input_validation.feature_count)}
                        </p>
                      </div>
                    )}

                    {predictionResult.warnings?.length > 0 && (
                      <div style={{
                        marginTop: '15px',
                        padding: '12px',
                        background: '#fffaeb',
                        border: '1px solid #fedf89',
                        borderRadius: '8px',
                        color: '#93370d',
                      }}>
                        <strong>Warnings</strong>
                        <ul>
                          {predictionResult.warnings.map((warning, index) => (
                            <li key={index}>{warning}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </>
            ) : (
              <p style={styles.muted}>
                The trained model did not return feature columns for prediction.
              </p>
            )}
          </div>
        </>
      )}
    </section>
  )
}

export default MachineLearningPage
