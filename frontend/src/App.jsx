import { useCallback, useEffect, useState } from "react";
import "./App.css";
import {
  EMPTY_PROFILE,
  SEX_OPTIONS,
  apiRequest,
  formatSex,
  formatSymptom,
  parseProfile,
  profileToForm,
  validatePassword,
} from "./api.js";

const TOKEN_KEY = "symptomai_token";

function ProfileFields({ value, onChange }) {
  const update = (field) => (event) =>
    onChange({ ...value, [field]: event.target.value });

  return (
    <div className="profile-grid">
      <label>
        Age (years)
        <input
          type="number"
          inputMode="numeric"
          min={0}
          max={120}
          step={1}
          value={value.age}
          onChange={update("age")}
          required
        />
      </label>
      <label>
        Sex
        <select value={value.sex} onChange={update("sex")} required>
          <option value="" disabled>
            Select…
          </option>
          {SEX_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </label>
      <label>
        Height (cm)
        <input
          type="number"
          inputMode="decimal"
          min={40}
          max={250}
          step="0.1"
          value={value.height_cm}
          onChange={update("height_cm")}
          required
        />
      </label>
      <label>
        Weight (kg)
        <input
          type="number"
          inputMode="decimal"
          min={2}
          max={350}
          step="0.1"
          value={value.weight_kg}
          onChange={update("weight_kg")}
          required
        />
      </label>
    </div>
  );
}
const HISTORY_PAGE_SIZE = 10;
const INSUFFICIENT_INFORMATION = "Insufficient information";

function readStoredToken() {
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

function storeToken(token) {
  try {
    if (token) {
      localStorage.setItem(TOKEN_KEY, token);
    } else {
      localStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // Storage can be unavailable (private mode); the session then lasts
    // until the page is reloaded.
  }
}

function App() {
  const [mode, setMode] = useState("login");
  const [token, setToken] = useState(readStoredToken);
  const [user, setUser] = useState(null);
  const [checkingSession, setCheckingSession] = useState(() => !!readStoredToken());

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [registerProfile, setRegisterProfile] = useState(EMPTY_PROFILE);

  const [editingProfile, setEditingProfile] = useState(false);
  const [profileForm, setProfileForm] = useState(EMPTY_PROFILE);
  const [profileSaving, setProfileSaving] = useState(false);
  const [profileError, setProfileError] = useState("");

  const [symptoms, setSymptoms] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [historyTotal, setHistoryTotal] = useState(0);

  const [agentResult, setAgentResult] = useState(null);
  const [agentLoading, setAgentLoading] = useState(false);
  const [agentError, setAgentError] = useState("");
  const [agentAnswers, setAgentAnswers] = useState([]);
  const [followUpDraft, setFollowUpDraft] = useState({});

  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  const resetSession = useCallback((notice = "") => {
    storeToken("");
    setToken("");
    setUser(null);
    setResult(null);
    setAgentResult(null);
    setAgentError("");
    setAgentAnswers([]);
    setFollowUpDraft({});
    setHistory([]);
    setHistoryTotal(0);
    setSymptoms("");
    setMessage("");
    setError(notice);
    setMode("login");
  }, []);

  // Authenticated request; an expired or invalid session logs the user out.
  const authRequest = useCallback(
    async (path, options = {}) => {
      try {
        return await apiRequest(path, { ...options, token });
      } catch (err) {
        if (err.status === 401) {
          resetSession("Your session has expired. Please log in again.");
        }
        throw err;
      }
    },
    [token, resetSession]
  );

  // Sayfa açıldığında kayıtlı oturumu kontrol et.
  useEffect(() => {
    if (!token || user) return;

    let cancelled = false;

    apiRequest("/me", { token })
      .then((currentUser) => {
        if (!cancelled) setUser(currentUser);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err.status === 401) {
          resetSession();
        } else {
          setError(err.message);
        }
      })
      .finally(() => {
        if (!cancelled) setCheckingSession(false);
      });

    return () => {
      cancelled = true;
    };
  }, [token, user, resetSession]);

  const loadHistory = useCallback(
    async (offset = 0) => {
      try {
        const data = await authRequest(
          `/analyses?limit=${HISTORY_PAGE_SIZE}&offset=${offset}`
        );
        const items = data.analyses || [];
        setHistory((current) => (offset === 0 ? items : [...current, ...items]));
        setHistoryTotal(data.total ?? items.length);
      } catch (err) {
        if (err.status !== 401) setError(err.message);
      }
    },
    [authRequest]
  );

  // Giriş yapılınca kullanıcının analiz geçmişini getir.
  useEffect(() => {
    if (!token || !user) return;

    let cancelled = false;

    apiRequest(`/analyses?limit=${HISTORY_PAGE_SIZE}&offset=0`, { token })
      .then((data) => {
        if (cancelled) return;
        setHistory(data.analyses || []);
        setHistoryTotal(data.total ?? 0);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err.status === 401) {
          resetSession("Your session has expired. Please log in again.");
        } else {
          setError(err.message);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [token, user, resetSession]);

  async function handleAuth(event) {
    event.preventDefault();
    setError("");
    setMessage("");

    let profile;
    if (mode === "register") {
      const passwordProblem = validatePassword(password);
      if (passwordProblem) {
        setError(passwordProblem);
        return;
      }
      const parsed = parseProfile(registerProfile);
      if (parsed.error) {
        setError(parsed.error);
        return;
      }
      profile = parsed.profile;
    }

    setLoading(true);

    try {
      if (mode === "register") {
        await apiRequest("/register", {
          method: "POST",
          body: { name, email, password, ...profile },
        });
      }

      // Kayıttan sonra da giriş yaparak token al.
      const data = await apiRequest("/login", {
        method: "POST",
        body: { email, password },
      });

      storeToken(data.access_token);
      setToken(data.access_token);
      setUser(data.user);
      setPassword("");
      setMessage(
        mode === "register"
          ? "Your account was created and you are logged in."
          : "You are logged in."
      );
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleAnalyze(event) {
    event.preventDefault();

    if (symptoms.trim().length < 3) {
      setError("Please describe your symptoms in at least 3 characters.");
      return;
    }

    setLoading(true);
    setError("");
    setMessage("");
    setResult(null);
    setAgentResult(null);
    setAgentError("");
    setAgentAnswers([]);
    setFollowUpDraft({});

    try {
      const data = await authRequest("/predict", {
        method: "POST",
        body: { symptoms: symptoms.trim() },
      });

      setResult(data);
      setMessage("Analysis complete.");
      await loadHistory(0);
    } catch (err) {
      if (err.status !== 401) setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function startEditingProfile() {
    setProfileForm(profileToForm(user));
    setProfileError("");
    setEditingProfile(true);
  }

  async function handleSaveProfile(event) {
    event.preventDefault();
    const parsed = parseProfile(profileForm);
    if (parsed.error) {
      setProfileError(parsed.error);
      return;
    }

    setProfileSaving(true);
    setProfileError("");
    try {
      const updated = await authRequest("/profile", {
        method: "PUT",
        body: parsed.profile,
      });
      setUser(updated);
      setEditingProfile(false);
    } catch (err) {
      if (err.status !== 401) setProfileError(err.message);
    } finally {
      setProfileSaving(false);
    }
  }

  async function handleAgentSummary() {
    if (!result) return;

    setAgentLoading(true);
    setAgentError("");
    setAgentResult(null);
    setAgentAnswers([]);
    setFollowUpDraft({});

    try {
      const data = await authRequest("/agent/extract", {
        method: "POST",
        body: { symptoms: result.input },
      });
      setAgentResult(data);
    } catch (err) {
      if (err.status !== 401) setAgentError(err.message);
    } finally {
      setAgentLoading(false);
    }
  }

  async function handleFollowUp(event) {
    event.preventDefault();
    const newAnswers = Object.entries(followUpDraft)
      .map(([question, answer]) => ({ question, answer: answer.trim() }))
      .filter((item) => item.answer);
    if (!result || newAnswers.length === 0) {
      setAgentError("Please answer at least one question.");
      return;
    }

    // The API accepts up to 5 answers; earlier rounds are resent so the
    // agent keeps everything the user has told it so far.
    const answers = [...agentAnswers, ...newAnswers].slice(-5);
    setAgentLoading(true);
    setAgentError("");

    try {
      const data = await authRequest("/agent/follow-up", {
        method: "POST",
        body: { symptoms: result.input, answers },
      });
      setAgentResult(data);
      setAgentAnswers(answers);
      setFollowUpDraft({});
    } catch (err) {
      if (err.status !== 401) setAgentError(err.message);
    } finally {
      setAgentLoading(false);
    }
  }

  async function handleDelete(analysisId) {
    if (!window.confirm("Delete this analysis from your history?")) return;

    setError("");
    try {
      await authRequest(`/analyses/${analysisId}`, { method: "DELETE" });
      setHistory((current) => current.filter((item) => item.id !== analysisId));
      setHistoryTotal((total) => Math.max(0, total - 1));
      if (result?.analysis_id === analysisId) {
        setResult(null);
        setAgentResult(null);
        setAgentAnswers([]);
      }
    } catch (err) {
      if (err.status !== 401) setError(err.message);
    }
  }

  const riskClass = result?.risk_level?.toLowerCase() || "";
  const insufficient = result?.classification === INSUFFICIENT_INFORMATION;

  if (checkingSession && !user) {
    return (
      <main className="auth-page">
        <p className="loading-text">Loading SymptomAI…</p>
      </main>
    );
  }

  // Giriş ve kayıt ekranı
  if (!token || !user) {
    return (
      <main className="auth-page">
        <section className="auth-card">
          <div className="brand">
            <div className="brand-icon">✚</div>
            <h1>SymptomAI</h1>
            <p>AI-Based Preliminary Health Assessment</p>
          </div>

          <div className="auth-heading">
            <h2>{mode === "login" ? "Welcome back" : "Create account"}</h2>
            <p>
              {mode === "login"
                ? "Log in to continue to SymptomAI."
                : "Create an account to save your analyses."}
            </p>
          </div>

          <form onSubmit={handleAuth} className="form">
            {mode === "register" && (
              <label>
                Full name
                <input
                  type="text"
                  placeholder="Your name"
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  maxLength={100}
                  autoComplete="name"
                  required
                />
              </label>
            )}

            <label>
              Email address
              <input
                type="email"
                placeholder="you@example.com"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                maxLength={254}
                autoComplete="email"
                required
              />
            </label>

            <label>
              Password
              <input
                type="password"
                placeholder={
                  mode === "register"
                    ? "8+ characters, a letter and a number"
                    : "Your password"
                }
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                minLength={mode === "register" ? 8 : 1}
                maxLength={72}
                autoComplete={
                  mode === "register" ? "new-password" : "current-password"
                }
                required
              />
            </label>

            {mode === "register" && (
              <fieldset className="profile-fieldset">
                <legend>Health profile</legend>
                <p className="field-hint">
                  Used to adjust risk guidance (e.g. for older adults,
                  young children and BMI).
                </p>
                <ProfileFields
                  value={registerProfile}
                  onChange={setRegisterProfile}
                />
              </fieldset>
            )}

            {error && <div className="alert error" role="alert">{error}</div>}
            {message && <div className="alert success">{message}</div>}

            <button className="primary-button" disabled={loading}>
              {loading
                ? "Please wait..."
                : mode === "login"
                  ? "Log in"
                  : "Create account"}
            </button>
          </form>

          <p className="switch-mode">
            {mode === "login"
              ? "Don't have an account?"
              : "Already have an account?"}{" "}
            <button
              type="button"
              className="text-button"
              onClick={() => {
                setMode(mode === "login" ? "register" : "login");
                setError("");
                setMessage("");
              }}
            >
              {mode === "login" ? "Sign up" : "Log in"}
            </button>
          </p>

          <p className="auth-footer">
            Your symptoms are personal information. Use this prototype for
            testing only.
          </p>
        </section>
      </main>
    );
  }

  // Ana uygulama
  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand compact" href="#home">
          <span className="brand-icon">✚</span>
          <span>SymptomAI</span>
        </a>

        <div className="user-menu">
          <span className="welcome">Hi, {user.name}</span>
          <button className="logout-button" onClick={() => resetSession()}>
            Log out
          </button>
        </div>
      </header>

      <main className="main-content" id="home">
        <section className="hero">
          <span className="eyebrow">AI-POWERED HEALTH SUPPORT</span>
          <h1>Understand your symptoms.</h1>
          <p>
            Describe how you're feeling to receive a preliminary,
            dataset-based assessment.
          </p>
        </section>

        <section className="panel profile-panel">
          <div className="panel-heading">
            <div>
              <h2>Your health profile</h2>
              <p>
                Age, sex, height and weight are used to adjust the risk
                guidance.
              </p>
            </div>
            {user.profile_complete && !editingProfile && (
              <button
                type="button"
                className="secondary-button"
                onClick={startEditingProfile}
              >
                Edit
              </button>
            )}
          </div>

          {user.profile_complete && !editingProfile ? (
            <dl className="profile-summary">
              <div>
                <dt>Age</dt>
                <dd>{user.age}</dd>
              </div>
              <div>
                <dt>Sex</dt>
                <dd>{formatSex(user.sex)}</dd>
              </div>
              <div>
                <dt>Height</dt>
                <dd>{user.height_cm} cm</dd>
              </div>
              <div>
                <dt>Weight</dt>
                <dd>{user.weight_kg} kg</dd>
              </div>
              <div>
                <dt>BMI</dt>
                <dd>
                  {user.bmi}
                  {user.age >= 18 && user.bmi_category
                    ? ` · ${user.bmi_category}`
                    : ""}
                </dd>
              </div>
            </dl>
          ) : (
            <form
              className="form"
              onSubmit={handleSaveProfile}
            >
              {!user.profile_complete && (
                <div className="alert warning">
                  Please complete your health profile before analysing
                  symptoms.
                </div>
              )}
              <ProfileFields
                value={editingProfile ? profileForm : profileToForm(user)}
                onChange={(next) => {
                  setEditingProfile(true);
                  setProfileForm(next);
                }}
              />
              {profileError && (
                <div className="alert error" role="alert">{profileError}</div>
              )}
              <div className="form-actions">
                {user.profile_complete && (
                  <button
                    type="button"
                    className="secondary-button"
                    onClick={() => setEditingProfile(false)}
                  >
                    Cancel
                  </button>
                )}
                <button className="primary-button" disabled={profileSaving}>
                  {profileSaving ? "Saving..." : "Save profile"}
                </button>
              </div>
            </form>
          )}
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Describe your symptoms</h2>
              <p>
                Include how you feel, which symptoms you have noticed and for
                how long. At least three recognised symptoms are needed for a
                model classification. English and basic Turkish are supported.
              </p>
            </div>
            <span className="panel-icon">✚</span>
          </div>

          <form onSubmit={handleAnalyze} className="form">
            <label>
              Symptoms
              <textarea
                value={symptoms}
                onChange={(event) => setSymptoms(event.target.value)}
                placeholder="Example: I have had a headache, fever and cough for two days..."
                rows={5}
                maxLength={5000}
                required
              />
            </label>

            <div className="form-bottom">
              <span className="character-count">
                {symptoms.length}/5000
              </span>
              <button
                className="primary-button analyze-button"
                disabled={loading || !user.profile_complete}
              >
                {loading ? "Analyzing..." : "Analyze symptoms →"}
              </button>
            </div>
          </form>

          {error && <div className="alert error" role="alert">{error}</div>}
          {message && <div className="alert success">{message}</div>}
        </section>

        {result && (
          <section className="panel result-panel" aria-live="polite">
            <div className="result-title">
              <div>
                <span className="eyebrow">YOUR RESULT</span>
                <h2>Preliminary assessment</h2>
              </div>
              <span className={`risk-badge ${riskClass}`}>
                {result.risk_level} RISK
              </span>
            </div>

            <div className="classification-box">
              <span className="result-label">Model classification</span>
              <h3>{result.classification}</h3>
              {insufficient ? (
                <p>
                  {result.symptom_count === 0
                    ? "No recognisable symptoms were found in your description"
                    : `Only ${result.symptom_count} recognised symptom${
                        result.symptom_count === 1 ? " was" : "s were"
                      } found`}
                  . One or two symptoms are not enough to suggest a
                  condition, so the model needs at least{" "}
                  {result.min_symptoms_for_classification ?? 3}. Describe
                  any other symptoms you have noticed. The risk guidance
                  below still applies.
                </p>
              ) : (
                <p>
                  This is the model's classification based on the dataset, not
                  a confirmed medical condition.
                </p>
              )}
              {!insufficient && result.top_classifications?.length > 1 && (
                <p className="alternatives">
                  Other close matches:{" "}
                  {result.top_classifications.slice(1).join(", ")}
                </p>
              )}
            </div>

            {result.low_confidence && !insufficient && (
              <div className="alert warning">
                <strong>Low confidence.</strong> Your description differs from
                the examples the model was trained on, so this classification
                is especially uncertain.
              </div>
            )}

            <div className="result-section">
              <h3>Detected symptoms</h3>
              {result.detected_symptoms?.length > 0 ? (
                <div className="symptom-tags">
                  {result.detected_symptoms.map((symptom) => (
                    <span className="symptom-tag" key={symptom}>
                      {formatSymptom(symptom)}
                    </span>
                  ))}
                </div>
              ) : (
                <p>No known symptoms were detected by the current dictionary.</p>
              )}
            </div>

            <div className="risk-message">
              <strong>Risk guidance</strong>
              <p>{result.risk_message}</p>
              {result.risk_factors?.length > 0 && (
                <>
                  <strong className="risk-factors-title">
                    Based on your profile
                  </strong>
                  <ul className="risk-factors">
                    {result.risk_factors.map((factor) => (
                      <li key={factor}>{factor}</li>
                    ))}
                  </ul>
                </>
              )}
            </div>

            <div className="result-section agent-section">
              <div className="agent-heading">
                <h3>AI symptom summary (optional)</h3>
                <button
                  type="button"
                  className="secondary-button"
                  onClick={handleAgentSummary}
                  disabled={agentLoading}
                >
                  {agentLoading ? "Summarizing..." : "Summarize with local AI"}
                </button>
              </div>
              <p>
                Uses a local Ollama language model to organise what you
                wrote and suggest follow-up questions. It may make mistakes.
              </p>

              {agentError && <div className="alert error">{agentError}</div>}

              {agentResult && (
                <>
                  <dl className="agent-result">
                    <dt>Symptoms</dt>
                    <dd>{agentResult.symptoms.join(", ") || "None stated"}</dd>
                    <dt>Duration</dt>
                    <dd>{agentResult.duration}</dd>
                    <dt>Severity</dt>
                    <dd>{agentResult.severity}</dd>
                    {agentResult.missing_information.length > 0 && (
                      <>
                        <dt>Missing information</dt>
                        <dd>{agentResult.missing_information.join(", ")}</dd>
                      </>
                    )}
                    {agentResult.uncertainty_notes.length > 0 && (
                      <>
                        <dt>Uncertainty</dt>
                        <dd>
                          <ul>
                            {agentResult.uncertainty_notes.map((note) => (
                              <li key={note}>{note}</li>
                            ))}
                          </ul>
                        </dd>
                      </>
                    )}
                  </dl>

                  {agentResult.follow_up_questions.length > 0 && (
                    <form className="form follow-up-form" onSubmit={handleFollowUp}>
                      <h4>Follow-up questions</h4>
                      {agentResult.follow_up_questions.map((question) => (
                        <label key={question}>
                          {question}
                          <input
                            type="text"
                            maxLength={500}
                            placeholder="Your answer (optional)"
                            value={followUpDraft[question] || ""}
                            onChange={(event) =>
                              setFollowUpDraft((draft) => ({
                                ...draft,
                                [question]: event.target.value,
                              }))
                            }
                          />
                        </label>
                      ))}
                      <button className="secondary-button" disabled={agentLoading}>
                        {agentLoading ? "Updating..." : "Update summary with my answers"}
                      </button>
                    </form>
                  )}

                  {agentResult.guardrail_actions?.length > 0 && (
                    <details className="guardrail-details">
                      <summary>
                        Safety checks applied ({agentResult.guardrail_actions.length})
                      </summary>
                      <ul>
                        {agentResult.guardrail_actions.map((action) => (
                          <li key={action}>{action}</li>
                        ))}
                      </ul>
                    </details>
                  )}
                </>
              )}
            </div>

            <p className="disclaimer">
              Important: SymptomAI is a student project and is not a medical
              diagnostic tool. Its risk rules and predictions are not
              clinically validated. Seek professional medical care when
              needed. For severe or rapidly worsening symptoms, seek urgent
              medical help.
            </p>
          </section>
        )}

        <section className="panel history-panel">
          <div className="panel-heading">
            <div>
              <h2>Recent analyses</h2>
              <p>
                Your saved analysis history
                {historyTotal > 0 ? ` (${historyTotal})` : ""}.
              </p>
            </div>
            <button
              className="secondary-button"
              onClick={() => loadHistory(0)}
              disabled={loading}
            >
              Refresh
            </button>
          </div>

          {history.length === 0 ? (
            <div className="empty-state">
              <span>▤</span>
              <p>No analyses yet. Submit your symptoms to get started.</p>
            </div>
          ) : (
            <div className="history-list">
              {history.map((item) => (
                <article className="history-item" key={item.id}>
                  <div className="history-item-main">
                    <h3>{item.classification}</h3>
                    <p>{item.symptoms}</p>
                    <time>
                      {item.created_at
                        ? new Date(item.created_at).toLocaleString()
                        : ""}
                    </time>
                  </div>
                  <div className="history-item-actions">
                    <span
                      className={`risk-badge ${(
                        item.risk_level || ""
                      ).toLowerCase()}`}
                    >
                      {item.risk_level || "UNKNOWN"}
                    </span>
                    <button
                      type="button"
                      className="text-button delete-button"
                      onClick={() => handleDelete(item.id)}
                      aria-label={`Delete analysis ${item.id}`}
                    >
                      Delete
                    </button>
                  </div>
                </article>
              ))}
              {history.length < historyTotal && (
                <button
                  type="button"
                  className="secondary-button load-more"
                  onClick={() => loadHistory(history.length)}
                >
                  Load more
                </button>
              )}
            </div>
          )}
        </section>

        <footer className="page-footer">
          <p>SymptomAI © 2026</p>
          <p>Educational prototype · Not a medical diagnosis</p>
        </footer>
      </main>
    </div>
  );
}

export default App;
