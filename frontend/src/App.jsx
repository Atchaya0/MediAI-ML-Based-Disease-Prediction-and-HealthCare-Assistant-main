import { useState, useEffect, useRef, useCallback } from "react";

const API = "http://localhost:5000/api";

// ── API helpers ───────────────────────────────────────────────────────────────
async function api(path, method = "GET", body = null, token = null) {
  const opts = {
    method,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    ...(body ? { body: JSON.stringify(body) } : {}),
  };
  try {
    const r = await fetch(`${API}${path}`, opts);
    return await r.json();
  } catch {
    return { error: "Server offline. Make sure backend is running on port 5000." };
  }
}

async function getAIResponse(message, history) {
  try {
    const validHistory = [
      ...history.slice(-6).map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: message }
    ];
    const r = await fetch(API + "/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: validHistory }),
    });
    const d = await r.json();
    return d.response || fallbackChat(message);
  } catch {
    return fallbackChat(message);
  }
}

function fallbackChat(msg) {
  const m = msg.toLowerCase();
  if (m.includes("emergency") || m.includes("911"))
    return "🚨 **EMERGENCY**: Call 108 or your local emergency number immediately! Do not wait.";
  if (m.includes("hospital"))
    return "🏥 Head to the **Hospitals** tab to find medical facilities near you with ratings and directions!";
  if (m.includes("symptom") || m.includes("pain") || m.includes("fever") || m.includes("sick"))
    return "🔬 Use the **Diagnose** tab to enter your symptoms and get AI-powered disease predictions with confidence scores!";
  if (m.includes("hello") || m.includes("hi") || m.includes("hey"))
    return "👋 Hello! I'm MediAI, your health assistant. Ask me about symptoms, diseases, medications, or use the tabs to diagnose and find hospitals!";
  return "I'm here to help with health questions! Try asking about symptoms, diseases, medications, or use the **Diagnose** tab for ML-powered analysis.";
}

const MOCK_HOSPITALS = [
  { id: 1, name: "City General Hospital",     distance: "0.8 km", rating: 4.5, phone: "+91-555-0101", type: "General",        beds: 450, emergency: true  },
  { id: 2, name: "St. Mary's Medical Center", distance: "1.2 km", rating: 4.8, phone: "+91-555-0102", type: "Multi-Specialty", beds: 320, emergency: true  },
  { id: 3, name: "HealthFirst Clinic",        distance: "2.1 km", rating: 4.2, phone: "+91-555-0103", type: "Clinic",          beds: 50,  emergency: false },
  { id: 4, name: "Apollo Diagnostics",        distance: "2.8 km", rating: 4.6, phone: "+91-555-0104", type: "Diagnostic",      beds: 80,  emergency: false },
  { id: 5, name: "Riverside Emergency Care",  distance: "3.5 km", rating: 4.3, phone: "+91-555-0105", type: "Emergency",       beds: 200, emergency: true  },
];

// Severity color map used across components
const SEVERITY_MAP = {
  Low:      { color: "#27AE60", icon: "🟢" },
  Moderate: { color: "#F39C12", icon: "🟡" },
  High:     { color: "#E74C3C", icon: "🔴" },
};

const getSeverityColor = (severity) => {
  if (severity === "High") return "#EF4444";
  if (severity === "Moderate") return "#FACC15";
  if (severity === "Low") return "#22C55E";
  return "#9CA3AF";
};

const getBarColor = (confidence) => {
  if (confidence >= 50) return "#EF4444";
  if (confidence >= 25) return "#22C55E";
  if (confidence >= 10) return "#FB923C";
  return "#FACC15";
};

// ── Styles ────────────────────────────────────────────────────────────────────
const S = {
  app:  { minHeight: "100vh", background: "var(--app-bg)", fontFamily: "'Segoe UI', system-ui, sans-serif", color: "var(--app-text)" },
  hdr:  { background: "var(--hdr-bg)", backdropFilter: "blur(20px)", borderBottom: "var(--hdr-border)", padding: "0 24px", display: "flex", alignItems: "center", justifyContent: "space-between", height: 64, position: "sticky", top: 0, zIndex: 100 },
  logo: { fontSize: 20, fontWeight: 800, background: "linear-gradient(90deg, #4FC3F7, #A78BFA)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" },
  nav:  { display: "flex", gap: 4, background: "var(--nav-bg)", padding: 4, borderRadius: 12, border: "var(--nav-border)" },
  nb:   (a) => ({ padding: "8px 14px", borderRadius: 8, border: "none", cursor: "pointer", fontSize: 12, fontWeight: 600, transition: "all 0.2s", background: a ? "linear-gradient(135deg, #4FC3F7, #A78BFA)" : "transparent", color: a ? "var(--nav-text-active)" : "var(--nav-text)" }),
  main: { flex: 1, padding: "32px 24px", maxWidth: 1200, margin: "0 auto", width: "100%", boxSizing: "border-box" },
  card: { background: "var(--card-bg)", backdropFilter: "blur(20px)", border: "var(--card-border)", borderRadius: 20, padding: 24 },
  inp:  { background: "var(--inp-bg)", border: "var(--inp-border)", borderRadius: 12, color: "var(--inp-text)", padding: "12px 16px", fontSize: 14, width: "100%", boxSizing: "border-box", outline: "none" },
  btn:  (v = "p") => ({ background: v === "p" ? "linear-gradient(135deg, #4FC3F7, #A78BFA)" : "var(--btn-s-bg)", border: v === "p" ? "none" : "var(--btn-s-border)", borderRadius: 12, color: v === "p" ? "#fff" : "var(--btn-s-text)", padding: "11px 22px", fontSize: 13, fontWeight: 600, cursor: "pointer", transition: "all 0.2s" }),
  tag:  { background: "var(--tag-bg)", border: "var(--tag-border)", borderRadius: 20, padding: "5px 12px", fontSize: 12, display: "inline-flex", alignItems: "center", gap: 6 },
};

// ── Small Components ──────────────────────────────────────────────────────────
function SeverityBadge({ level }) {
  const map = { Low: ["#27AE60", "🟢"], Moderate: ["#F39C12", "🟡"], High: ["#E74C3C", "🔴"] };
  const [c, icon] = map[level] || ["#888", "⚪"];
  return (
    <span style={{ background: c + "20", color: c, border: `1px solid ${c}40`, padding: "3px 10px", borderRadius: 20, fontSize: 11, fontWeight: 700, letterSpacing: 1 }}>
      {icon} {level?.toUpperCase()}
    </span>
  );
}

function Bar({ value, color }) {
  return (
    <div style={{ background: "#ffffff10", borderRadius: 10, height: 8, overflow: "hidden" }}>
      <div style={{ width: `${value}%`, height: "100%", background: `linear-gradient(90deg, ${color}, ${color}88)`, borderRadius: 10, transition: "width 1.2s ease" }} />
    </div>
  );
}

function Stars({ rating }) {
  return (
    <span>
      {[1, 2, 3, 4, 5].map((i) => (
        <span key={i} style={{ color: i <= rating ? "#FFD700" : "#333", fontSize: 13 }}>
          {i <= rating ? "★" : "☆"}
        </span>
      ))}
      <span style={{ fontSize: 12, color: "#888", marginLeft: 4 }}>{rating}</span>
    </span>
  );
}

// ── HOME ──────────────────────────────────────────────────────────────────────
function Home({ user, backendOk, modelAccuracy, setTab }) {
  return (
    <div>
      <h2 style={{ fontSize: 26, fontWeight: 800, margin: "0 0 6px" }}>Welcome, {user.username}! 👋</h2>
      <p style={{ color: "#666", marginBottom: 28 }}>AI-powered health insights at your fingertips</p>

      {backendOk === false && (
        <div style={{ ...S.card, marginBottom: 20, background: "rgba(231,76,60,0.08)", borderColor: "rgba(231,76,60,0.2)" }}>
          <h4 style={{ color: "#E74C3C", margin: "0 0 8px" }}>⚠️ Backend Not Running</h4>
          <p style={{ fontSize: 13, color: "#ccc", margin: 0 }}>
            Start the ML backend:{" "}
            <code style={{ background: "rgba(255,255,255,0.1)", padding: "2px 8px", borderRadius: 6 }}>
              cd backend &amp;&amp; python app.py
            </code>
          </p>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 16, marginBottom: 28 }}>
        {[
          { icon: "🔬", title: "AI Diagnose", desc: "42 diseases · 134 symptoms", tab: "diagnose",  c: "#4FC3F7" },
          { icon: "💬", title: "AI Chat",      desc: "Claude-powered assistant",  tab: "chat",      c: "#A78BFA" },
          { icon: "🏥", title: "Hospitals",    desc: "Find nearby facilities",    tab: "hospitals", c: "#27AE60" },
          { icon: "📊", title: "Analytics",    desc: "Usage & statistics",        tab: "admin",     c: "#F39C12" },
        ].map((i) => (
          <div key={i.tab} onClick={() => setTab(i.tab)} style={{ ...S.card, cursor: "pointer", position: "relative", overflow: "hidden" }}>
            <div style={{ position: "absolute", top: 0, left: 0, right: 0, height: 3, background: i.c }} />
            <div style={{ fontSize: 32, marginBottom: 10 }}>{i.icon}</div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>{i.title}</div>
            <div style={{ fontSize: 12, color: "#666", marginTop: 4 }}>{i.desc}</div>
          </div>
        ))}
      </div>

      {modelAccuracy && (
        <div style={S.card}>
          <h3 style={{ margin: "0 0 18px", fontSize: 15 }}>🤖 ML Model Performance</h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 12 }}>
            {Object.entries(modelAccuracy).map(([name, acc]) => (
              <div key={name} style={{ background: "rgba(255,255,255,0.04)", borderRadius: 12, padding: 14, textAlign: "center" }}>
                <div style={{ fontSize: 20, fontWeight: 800, color: acc >= 0.99 ? "#27AE60" : "#4FC3F7" }}>
                  {(acc * 100).toFixed(1)}%
                </div>
                <div style={{ fontSize: 11, color: "#666", marginTop: 4, textTransform: "capitalize" }}>
                  {name.replace(/_/g, " ")}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div style={{ ...S.card, marginTop: 16, background: "rgba(231,76,60,0.06)", borderColor: "rgba(231,76,60,0.15)" }}>
        <b style={{ color: "#E74C3C" }}>🚨 Emergency?</b>{" "}
        <span style={{ fontSize: 14, color: "#ccc" }}>
          Call <b style={{ color: "#fff" }}>108</b> or your local emergency number immediately. This app is for informational purposes only.
        </span>
      </div>
    </div>
  );
}

// ── DIAGNOSE ──────────────────────────────────────────────────────────────────
function Diagnose({ symptoms, setSymptoms, allSymptoms, predictions, setPredictions,
  diagnosing, selected, setSelected, diagError, modelAccuracy, runDiagnosis }) {

  const [sympInput, setSympInput] = useState("");
  const inputRef = useRef(null);

  const filtered = allSymptoms.filter(
    (s) => sympInput.length > 1 && s.includes(sympInput.toLowerCase().replace(/ /g, "_")) && !symptoms.includes(s)
  );

  const addSymptom = useCallback((s) => {
    if (!symptoms.includes(s)) setSymptoms((p) => [...p, s]);
    setSympInput("");
    setTimeout(() => inputRef.current?.focus(), 0);
  }, [symptoms, setSymptoms]);

  return (
    <div style={{ display: "grid", gridTemplateColumns: selected ? "1fr 1fr" : "1fr", gap: 24 }}>
      <div>
        <h2 style={{ fontSize: 22, fontWeight: 800, marginBottom: 6 }}>🔬 ML Disease Predictor</h2>
        <p style={{ color: "#666", fontSize: 13, marginBottom: 24 }}>Random Forest + SVM + Gradient Boosting Ensemble</p>

        <div style={{ ...S.card, marginBottom: 20 }}>
          <h3 style={{ margin: "0 0 16px", fontSize: 15 }}>Enter Your Symptoms</h3>

          <div style={{ position: "relative", marginBottom: 14 }}>
            <input
              ref={inputRef}
              autoComplete="off"
              autoCorrect="off"
              autoCapitalize="off"
              spellCheck="false"
              style={S.inp}
              placeholder="Type a symptom (e.g. fever, headache, cough)..."
              value={sympInput}
              onChange={(e) => setSympInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && sympInput.trim())
                  addSymptom(sympInput.trim().toLowerCase().replace(/ /g, "_"));
              }}
            />
            {filtered.length > 0 && (
              <div style={{ position: "absolute", top: "100%", left: 0, right: 0, zIndex: 50, background: "#0d1b2a", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12, overflow: "hidden", marginTop: 4, maxHeight: 200, overflowY: "auto" }}>
                {filtered.slice(0, 8).map((s) => (
                  <div key={s}
                    onMouseDown={(e) => { e.preventDefault(); addSymptom(s); }}
                    style={{ padding: "9px 16px", cursor: "pointer", fontSize: 13, borderBottom: "1px solid rgba(255,255,255,0.04)" }}
                    onMouseOver={(e) => (e.currentTarget.style.background = "rgba(255,255,255,0.06)")}
                    onMouseOut={(e)  => (e.currentTarget.style.background = "transparent")}>
                    + {s.replace(/_/g, " ")}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, minHeight: 36, marginBottom: 14 }}>
            {symptoms.map((s) => (
              <span key={s} style={S.tag} onClick={() => setSymptoms((p) => p.filter((x) => x !== s))}>
                {s.replace(/_/g, " ")} <span style={{ color: "#E74C3C", fontWeight: 700 }}>×</span>
              </span>
            ))}
          </div>

          <div style={{ marginBottom: 16 }}>
            <p style={{ fontSize: 11, color: "#555", marginBottom: 8 }}>Quick add common symptoms:</p>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {["fever", "headache", "cough", "fatigue", "nausea", "dizziness", "chest_pain", "vomiting"]
                .filter((s) => !symptoms.includes(s))
                .map((s) => (
                  <button key={s} style={{ ...S.btn("s"), padding: "5px 10px", fontSize: 11 }}
                    onClick={() => setSymptoms((p) => [...p, s])}>
                    + {s.replace(/_/g, " ")}
                  </button>
                ))}
            </div>
          </div>

          {diagError && (
            <div style={{ color: "#E74C3C", fontSize: 13, marginBottom: 12, padding: "10px 14px", background: "rgba(231,76,60,0.1)", borderRadius: 10 }}>
              ⚠️ {diagError}
            </div>
          )}

          <button style={{ ...S.btn(), width: "100%", opacity: symptoms.length ? 1 : 0.5 }}
            onClick={runDiagnosis} disabled={!symptoms.length || diagnosing}>
            {diagnosing ? "🔄 Analyzing with ML models..." : `🔬 Predict Disease (${symptoms.length} symptoms)`}
          </button>
        </div>

        {predictions.length > 0 && (
          <div style={S.card}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 18 }}>
              <h3 style={{ margin: 0, fontSize: 15 }}>📊 ML Prediction Results</h3>
              <span style={{ fontSize: 11, color: "#666" }}>Click for details →</span>
            </div>
            {predictions.map((p, i) => (
              <div key={p.disease} onClick={() => setSelected(p)} style={{ padding: 16, borderRadius: 14, marginBottom: 12, cursor: "pointer", background: i === 0 ? "rgba(76,195,247,0.08)" : "rgba(255,255,255,0.03)", border: `1px solid ${i === 0 ? "rgba(76,195,247,0.25)" : "rgba(255,255,255,0.06)"}`, transition: "all 0.2s" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 10 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <span style={{ fontSize: 26 }}>{p.icon}</span>
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 14 }}>{p.disease}</div>
                      <div style={{ display: "flex", gap: 6, marginTop: 4, flexWrap: "wrap" }}>
                        <SeverityBadge level={p.severity} />
                        {i === 0 && <span style={{ fontSize: 11, color: "#4FC3F7", background: "rgba(76,195,247,0.1)", padding: "2px 8px", borderRadius: 10 }}>Top Match</span>}
                        <span style={{ fontSize: 11, color: "#888", background: "rgba(255,255,255,0.05)", padding: "2px 8px", borderRadius: 10 }}>{p.models_agreed}/3 models</span>
                      </div>
                    </div>
                  </div>
                  <div style={{ fontSize: 26, fontWeight: 900, color: getSeverityColor(p.severity) }}>{p.confidence}%</div>
                </div>
                <Bar value={p.confidence} color={getBarColor(p.confidence)} />
              </div>
            ))}
            <div style={{ fontSize: 11, color: "#444", textAlign: "center", marginTop: 8 }}>
              ⚕️ Informational only — consult a qualified doctor for diagnosis
            </div>
          </div>
        )}
      </div>

      {selected && (
        <div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
            <h2 style={{ fontSize: 18, fontWeight: 800, margin: 0 }}>{selected.icon} {selected.disease}</h2>
            <button style={{ ...S.btn("s"), padding: "7px 14px", fontSize: 12 }} onClick={() => setSelected(null)}>✕ Close</button>
          </div>

          <div style={{ ...S.card, marginBottom: 14, background: `rgba(${selected.color.slice(1).match(/../g).map((x) => parseInt(x, 16)).join(",")},0.08)` }}>
            <div style={{ display: "flex", gap: 16, alignItems: "center" }}>
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: 32, fontWeight: 900, color: getSeverityColor(selected.severity) }}>{selected.confidence}%</div>
                <div style={{ fontSize: 11, color: "#666" }}>Confidence</div>
              </div>
              <div style={{ flex: 1 }}>
                <SeverityBadge level={selected.severity} />
                <p style={{ fontSize: 13, color: "#888", margin: "8px 0 0" }}>Matched by {selected.models_agreed} of 3 ML models</p>
              </div>
            </div>
          </div>

          {[
            { title: "🛡️ Precautions",              items: selected.precautions,                                       color: "#3498DB" },
            { title: "💊 Natural Remedies",          items: selected.remedies,                                         color: "#27AE60" },
            { title: "🌿 Lifestyle Recommendations", items: selected.lifestyle,                                        color: "#9B59B6" },
            { title: "🔍 Common Symptoms",           items: selected.common_symptoms?.map((s) => s.replace(/_/g, " ")), color: "#F39C12" },
          ].filter((s) => s.items?.length).map((sec) => (
            <div key={sec.title} style={{ ...S.card, marginBottom: 14 }}>
              <h4 style={{ margin: "0 0 14px", color: sec.color, fontSize: 14 }}>{sec.title}</h4>
              {sec.items.map((item, i) => (
                <div key={i} style={{ display: "flex", gap: 8, marginBottom: 8, alignItems: "flex-start" }}>
                  <span style={{ color: sec.color, flexShrink: 0, marginTop: 2 }}>▪</span>
                  <span style={{ fontSize: 13, color: "#ccc", lineHeight: 1.5 }}>{item}</span>
                </div>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ── CHAT ──────────────────────────────────────────────────────────────────────
function Chat({ messages, setMessages, chatInput, setChatInput, typing, setTyping, chatEnd, token }) {
  const sendChat = async () => {
    if (!chatInput.trim()) return;
    const msg     = { role: "user", content: chatInput, ts: new Date() };
    const updated = [...messages, msg];
    setMessages(updated);
    setChatInput("");
    setTyping(true);
    const resp = await getAIResponse(chatInput, updated);
    setTyping(false);
    setMessages((p) => [...p, { role: "assistant", content: resp, ts: new Date() }]);
    if (token) api("/chat/save", "POST", { messages: updated }, token);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "calc(100vh - 180px)", minHeight: 500 }}>
      <h2 style={{ fontSize: 22, fontWeight: 800, margin: "0 0 20px" }}>💬 MediAI Health Chat</h2>
      <div style={{ ...S.card, flex: 1, overflowY: "auto", display: "flex", flexDirection: "column", gap: 14, marginBottom: 14 }}>
        {messages.map((m, i) => (
          <div key={i} style={{ display: "flex", justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
            <div style={{ maxWidth: "78%", background: m.role === "user" ? "linear-gradient(135deg, #4FC3F7, #A78BFA)" : "rgba(255,255,255,0.06)", padding: "12px 16px", borderRadius: m.role === "user" ? "20px 20px 4px 20px" : "4px 20px 20px 20px", fontSize: 14, lineHeight: 1.6 }}>
              {m.content.split("\n").map((line, j) => (
                <div key={j}>{line.split("**").map((part, k) => (k % 2 === 1 ? <strong key={k}>{part}</strong> : part))}</div>
              ))}
              <div style={{ fontSize: 10, color: "rgba(255,255,255,0.35)", marginTop: 5, textAlign: "right" }}>
                {m.ts?.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
              </div>
            </div>
          </div>
        ))}
        {typing && (
          <div style={{ display: "flex" }}>
            <div style={{ background: "rgba(255,255,255,0.06)", padding: "14px 18px", borderRadius: "4px 20px 20px 20px", fontSize: 16, letterSpacing: 6 }}>•••</div>
          </div>
        )}
        <div ref={chatEnd} />
      </div>
      <div style={{ ...S.card, padding: 14 }}>
        <div style={{ display: "flex", gap: 6, marginBottom: 10, flexWrap: "wrap" }}>
          {["I have fever and headache", "What are symptoms of dengue?", "Find me a hospital", "I feel dizzy and nauseous"].map((q) => (
            <button key={q} style={{ ...S.btn("s"), padding: "5px 10px", fontSize: 11 }} onClick={() => setChatInput(q)}>{q}</button>
          ))}
        </div>
        <div style={{ display: "flex", gap: 10 }}>
          <input style={{ ...S.inp, flex: 1 }} placeholder="Ask MediAI anything about your health..."
            value={chatInput} onChange={(e) => setChatInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && sendChat()} />
          <button style={{ ...S.btn(), padding: "12px 18px" }} onClick={sendChat}>➤</button>
        </div>
      </div>
    </div>
  );
}

// ── HOSPITALS ─────────────────────────────────────────────────────────────────
function Hospitals({ locStatus, hospitals, findHospitals, location, activeCategory, setActiveCategory }) {
  return (
    <div>
      <h2 style={{ fontSize: 22, fontWeight: 800, marginBottom: 6 }}>🏥 Nearby Hospitals</h2>
      <p style={{ color: "#666", fontSize: 13, marginBottom: 24 }}>Real-time geolocation + hospital directory</p>
      {locStatus === "idle" && (
        <div style={{ ...S.card, textAlign: "center", padding: 52 }}>
          <div style={{ fontSize: 60, marginBottom: 16 }}>📍</div>
          <h3 style={{ margin: "0 0 10px" }}>Find Hospitals Near You</h3>
          <p style={{ color: "#666", fontSize: 14, marginBottom: 24 }}>Allow location access to find the nearest medical facilities</p>
          <button style={{ ...S.btn(), padding: "13px 32px" }} onClick={() => findHospitals()}>📍 Enable Location & Search</button>
        </div>
      )}
      {locStatus === "loading" && (
        <div style={{ ...S.card, textAlign: "center", padding: 52 }}>
          <div style={{ fontSize: 48 }}>🔄</div>
          <p style={{ color: "#888", marginTop: 14 }}>Detecting your location...</p>
        </div>
      )}
      {locStatus === "found" && (
        <div>
          <div style={{ ...S.card, marginBottom: 20, padding: "10px 18px", background: "rgba(39,174,96,0.08)", borderColor: "rgba(39,174,96,0.2)" }}>
            <span style={{ color: "#27AE60", fontWeight: 600, fontSize: 13 }}>✅ Location found — {hospitals.length} nearby facilities</span>
          </div>
          
          <div style={{ display: "flex", gap: "10px", marginBottom: "20px", flexWrap: "wrap" }}>
            {["All", "General", "Eye", "Dental", "ENT", "Cardiology"].map((cat) => (
              <button
                key={cat}
                onClick={() => setActiveCategory(cat)}
                style={{
                  ...S.btn(activeCategory === cat ? "p" : ""), 
                  padding: "8px 16px",
                  fontSize: "13px",
                  borderRadius: "20px",
                }}
              >
                {cat}
              </button>
            ))}
          </div>
          {location.lat && location.lng && (
            <div style={{ ...S.card, marginBottom: 20, padding: 0, overflow: "hidden" }}>
              <iframe
                title="Hospital Map"
                width="100%"
                height="350"
                style={{ border: 0, background: "#e5e3df", filter: "invert(90%) hue-rotate(180deg)" }}
                loading="lazy"
                src={`https://www.openstreetmap.org/export/embed.html?bbox=${location.lng-0.05},${location.lat-0.05},${location.lng+0.05},${location.lat+0.05}&layer=mapnik&marker=${location.lat},${location.lng}`}>
              </iframe>
            </div>
          )}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(300px, 1fr))", gap: 16 }}>
            {hospitals.map((h) => (
              <div key={h.id} style={S.card}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 10 }}>
                  <div>
                    <h3 style={{ margin: 0, fontSize: 15, fontWeight: 700 }}>{h.name}</h3>
                    <span style={{ fontSize: 11, color: "#888", background: "rgba(255,255,255,0.06)", padding: "2px 8px", borderRadius: 10, marginTop: 4, display: "inline-block" }}>{h.type}</span>
                  </div>
                  {h.emergency && <span style={{ fontSize: 11, color: "#E74C3C", background: "rgba(231,76,60,0.1)", padding: "4px 10px", borderRadius: 20, fontWeight: 700, flexShrink: 0 }}>🚨 24/7 ER</span>}
                </div>
                <Stars rating={h.rating} />
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, margin: "14px 0" }}>
                  <div style={{ background: "rgba(255,255,255,0.04)", borderRadius: 10, padding: 10, textAlign: "center" }}>
                    <div style={{ fontSize: 16, marginBottom: 2 }}>📍</div>
                    <div style={{ fontSize: 12, fontWeight: 700 }}>{h.distance}</div>
                  </div>
                  <div style={{ background: "rgba(255,255,255,0.04)", borderRadius: 10, padding: 10, textAlign: "center" }}>
                    <div style={{ fontSize: 16, marginBottom: 2 }}>🛏️</div>
                    <div style={{ fontSize: 12, fontWeight: 700 }}>{h.beds} beds</div>
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <a href={`tel:${h.phone}`} style={{ ...S.btn("s"), textDecoration: "none", flex: 1, textAlign: "center", fontSize: 12 }}>📞 Call</a>
                  <a href={`https://maps.google.com/?q=${encodeURIComponent(h.name)}`} target="_blank" rel="noreferrer" style={{ ...S.btn(), textDecoration: "none", flex: 1, textAlign: "center", fontSize: 12 }}>🗺️ Directions</a>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ── HISTORY ✅ FIXED — fetches from MongoDB every time tab opens ───────────────
function History({ token, setTab }) {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState("");

  // Fetch fresh from MongoDB every time this tab mounts
  useEffect(() => {
    setLoading(true);
    setError("");

    if (!token || token === "demo") {
      setLoading(false);
      setError("Please login with a real account to see your diagnosis history.");
      return;
    }

    api("/history", "GET", null, token).then((r) => {
      setLoading(false);
      if (r.error) { setError(r.error); return; }
      setHistory(r.history || []);
    });
  }, [token]);

  if (loading) return (
    <div>
      <h2 style={{ fontSize: 22, fontWeight: 800, marginBottom: 24 }}>📋 Diagnosis History</h2>
      <div style={{ ...S.card, textAlign: "center", padding: 48 }}>
        <div style={{ fontSize: 40, marginBottom: 12 }}>🔄</div>
        <p style={{ color: "#888" }}>Loading your history from MongoDB...</p>
      </div>
    </div>
  );

  if (error) return (
    <div>
      <h2 style={{ fontSize: 22, fontWeight: 800, marginBottom: 24 }}>📋 Diagnosis History</h2>
      <div style={{ ...S.card, textAlign: "center", padding: 48, background: "rgba(231,76,60,0.06)", borderColor: "rgba(231,76,60,0.15)" }}>
        <div style={{ fontSize: 40, marginBottom: 12 }}>⚠️</div>
        <p style={{ color: "#E74C3C" }}>{error}</p>
      </div>
    </div>
  );

  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 24 }}>
        <h2 style={{ fontSize: 22, fontWeight: 800, margin: 0 }}>📋 Diagnosis History</h2>
        <span style={{ fontSize: 12, color: "#4FC3F7", background: "rgba(76,195,247,0.1)", padding: "5px 14px", borderRadius: 20, border: "1px solid rgba(76,195,247,0.2)" }}>
          🗄️ {history.length} record{history.length !== 1 ? "s" : ""} in MongoDB
        </span>
      </div>

      {history.length === 0 ? (
        <div style={{ ...S.card, textAlign: "center", padding: 48 }}>
          <div style={{ fontSize: 48, marginBottom: 12 }}>📭</div>
          <p style={{ color: "#666" }}>No diagnosis history yet. Run your first diagnosis!</p>
          <button style={{ ...S.btn(), marginTop: 16 }} onClick={() => setTab("diagnose")}>🔬 Go to Diagnose</button>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {history.map((h, i) => {
            const sev     = h.severity || "Moderate";
            const sevInfo = SEVERITY_MAP[sev] || SEVERITY_MAP.Moderate;
            let dateStr = "—", timeStr = "—";
            try {
              const d = new Date(h.timestamp);
              dateStr = d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
              timeStr = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
            } catch {}

            return (
              <div key={i} style={{ ...S.card, borderLeft: `4px solid ${sevInfo.color}` }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                  <div style={{ flex: 1 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
                      <div style={{ fontWeight: 700, fontSize: 16 }}>{h.top_prediction || "Unknown"}</div>
                      <SeverityBadge level={sev} />
                    </div>
                    <div style={{ fontSize: 12, color: "#666", marginBottom: 6 }}>
                      🩺 <b>Symptoms:</b> {h.symptoms?.join(", ") || "—"}
                    </div>
                    <div style={{ fontSize: 11, color: "#555" }}>
                      📅 {dateStr} &nbsp; ⏰ {timeStr}
                    </div>
                  </div>
                  <div style={{ textAlign: "center", marginLeft: 16, flexShrink: 0 }}>
                    <div style={{ fontSize: 28, fontWeight: 900, color: sevInfo.color }}>{h.confidence}%</div>
                    <div style={{ fontSize: 10, color: "#555" }}>confidence</div>
                  </div>
                </div>
                <div style={{ marginTop: 12 }}>
                  <Bar value={h.confidence} color={sevInfo.color} />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

// ── MAIN APP ──────────────────────────────────────────────────────────────────
export default function App() {
  const [tab,       setTab]       = useState("home");
  const [user,      setUser]      = useState(null);
  const [token,     setToken]     = useState(null);
  const [authMode,  setAuthMode]  = useState("login");
  const [authForm,  setAuthForm]  = useState({ username: "", email: "", password: "" });
  const [authErr,   setAuthErr]   = useState("");
  const [backendOk, setBackendOk] = useState(null);
  const [theme, setTheme] = useState("light");

  useEffect(() => {
    const savedTheme = localStorage.getItem("theme");
    if (savedTheme) setTheme(savedTheme);
  }, []);

  useEffect(() => {
    document.body.className = theme;
    localStorage.setItem("theme", theme);
  }, [theme]);

  // Diagnosis
  const [symptoms,      setSymptoms]      = useState([]);
  const [allSymptoms,   setAllSymptoms]   = useState([]);
  const [predictions,   setPredictions]   = useState([]);
  const [diagnosing,    setDiagnosing]    = useState(false);
  const [selected,      setSelected]      = useState(null);
  const [modelAccuracy, setModelAccuracy] = useState(null);
  const [diagError,     setDiagError]     = useState("");

  // Chat
  const [messages,  setMessages]  = useState([
    { role: "assistant", content: "👋 Hello! I'm **MediAI**, powered by real ML models (Random Forest + SVM + Gradient Boosting).\n\nI can help you:\n• 🔬 Analyze symptoms & predict diseases\n• 💊 Provide precautions & remedies\n• 🏥 Find nearby hospitals\n• ❓ Answer health questions\n\nWhat would you like help with today?", ts: new Date() },
  ]);
  const [chatInput, setChatInput] = useState("");
  const [typing,    setTyping]    = useState(false);
  const chatEnd = useRef(null);

  // Hospitals
  const [locStatus, setLocStatus] = useState("idle");
  const [hospitals, setHospitals] = useState([]);
  const [location, setLocation] = useState({ lat: null, lng: null });
  const [activeCategory, setActiveCategory] = useState("All");


  useEffect(() => { chatEnd.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  useEffect(() => {
    api("/health").then((r) => {
      setBackendOk(!r.error);
      if (!r.error) setModelAccuracy(r.accuracy);
    });
    api("/symptoms").then((r) => { if (r.symptoms) setAllSymptoms(r.symptoms); });
  }, []);



  const handleAuth = async () => {
    setAuthErr("");
    const res = await api(authMode === "login" ? "/login" : "/register", "POST", authForm);
    if (res.error) { setAuthErr(res.error); return; }
    setUser({ username: res.username, email: res.email });
    setToken(res.token);
  };

  const runDiagnosis = useCallback(async () => {
    if (!symptoms.length) return;
    setDiagnosing(true); setDiagError(""); setSelected(null); setPredictions([]);
    const res = await api("/predict", "POST", { symptoms }, token);
    setDiagnosing(false);
    if (res.error) { setDiagError(res.error); return; }
    setPredictions(res.predictions || []);
    setModelAccuracy(res.model_accuracy);
  }, [symptoms, token]);

  useEffect(() => {
    if (location.lat && location.lng) {
      const fetchHospitals = async () => {
        setLocStatus("loading");
        try {
          const url = `/hospitals?lat=${location.lat}&lng=${location.lng}&category=${encodeURIComponent(activeCategory)}`;
          console.log("[Frontend] Fetching API:", url);
          const res = await api(url, "GET");
          if (!res.error) {
            setHospitals(res.hospitals || []);
          } else {
            setHospitals([]); 
          }
          setLocStatus("found");
        } catch (err) {
          console.error(err);
          setHospitals([]);
          setLocStatus("found");
        }
      };
      fetchHospitals();
    }
  }, [location.lat, location.lng, activeCategory]);

  const findHospitals = () => {
    setLocStatus("loading");
    if (navigator.geolocation) {
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          setLocation({
            lat: pos.coords.latitude,
            lng: pos.coords.longitude
          });
          // The useEffect will trigger automatically
        },
        (err) => {
          console.error("Location denied", err);
          alert("Location access denied. Cannot find nearby hospitals.");
          setLocStatus("idle");
        }
      );
    } else {
      alert("Geolocation is not supported by your browser.");
      setLocStatus("idle");
    }
  };

  // ── Auth Screen ────────────────────────────────────────────────────────────
  if (!user) return (
    <div style={{ ...S.app, display: "flex", justifyContent: "center", alignItems: "center", minHeight: "100vh", padding: 20 }}>
      <div style={{ ...S.card, width: "100%", maxWidth: 420 }}>
        <div style={{ textAlign: "center", marginBottom: 28 }}>
          <div style={{ fontSize: 52 }}>⚕️</div>
          <div style={S.logo}>MediAI Health Assistant</div>
          <p style={{ color: "#666", fontSize: 13, marginTop: 6 }}>Real ML-Powered Disease Prediction</p>
          <div style={{ display: "flex", justifyContent: "center", gap: 8, marginTop: 10, flexWrap: "wrap" }}>
            {["RF: 99.1%", "SVM: 99.9%", "GB: 97.0%"].map((t) => (
              <span key={t} style={{ background: "rgba(76,195,247,0.1)", border: "1px solid rgba(76,195,247,0.2)", borderRadius: 20, padding: "3px 10px", fontSize: 11, color: "#4FC3F7" }}>{t}</span>
            ))}
          </div>
        </div>

        {backendOk === false && (
          <div style={{ background: "rgba(231,76,60,0.1)", border: "1px solid rgba(231,76,60,0.3)", borderRadius: 12, padding: 12, marginBottom: 16, fontSize: 13, color: "#E74C3C" }}>
            ⚠️ Backend offline. Start: <code>cd backend &amp;&amp; python app.py</code>
          </div>
        )}
        {backendOk === true && (
          <div style={{ background: "rgba(39,174,96,0.1)", border: "1px solid rgba(39,174,96,0.3)", borderRadius: 12, padding: 12, marginBottom: 16, fontSize: 13, color: "#27AE60" }}>
            ✅ Backend connected — MongoDB ✅ — Models loaded
          </div>
        )}

        <div style={{ display: "flex", marginBottom: 20, background: "rgba(255,255,255,0.04)", borderRadius: 12, padding: 4 }}>
          {["login", "register"].map((m) => (
            <button key={m} onClick={() => setAuthMode(m)} style={{ ...S.nb(authMode === m), flex: 1 }}>
              {m === "login" ? "Sign In" : "Register"}
            </button>
          ))}
        </div>

        {authMode === "register" && (
          <input style={{ ...S.inp, marginBottom: 12 }} placeholder="Full Name" value={authForm.username}
            onChange={(e) => setAuthForm((p) => ({ ...p, username: e.target.value }))} />
        )}
        <input style={{ ...S.inp, marginBottom: 12 }} placeholder="Email" type="email" value={authForm.email}
          onChange={(e) => setAuthForm((p) => ({ ...p, email: e.target.value }))} />
        <input style={{ ...S.inp, marginBottom: 16 }} placeholder="Password" type="password" value={authForm.password}
          onChange={(e) => setAuthForm((p) => ({ ...p, password: e.target.value }))}
          onKeyDown={(e) => e.key === "Enter" && handleAuth()} />

        {authErr && <p style={{ color: "#E74C3C", fontSize: 13, marginBottom: 12 }}>❌ {authErr}</p>}
        <button style={{ ...S.btn(), width: "100%", marginBottom: 10 }} onClick={handleAuth}>
          {authMode === "login" ? "Sign In" : "Create Account"}
        </button>
        <button style={{ ...S.btn("s"), width: "100%" }}
          onClick={() => { setUser({ username: "Demo User", email: "demo@mediapp.ai" }); setToken("demo"); }}>
          ⚡ Quick Demo (No Login)
        </button>
        <p style={{ textAlign: "center", fontSize: 11, color: "#444", marginTop: 16 }}>🔒 Secure · Private · MongoDB Powered</p>
      </div>
    </div>
  );

  const TABS = [
    { id: "home",      label: "🏠 Home"      },
    { id: "diagnose",  label: "🔬 Diagnose"  },
    { id: "chat",      label: "💬 Chat"      },
    { id: "hospitals", label: "🏥 Hospitals" },
    { id: "history",   label: "📋 History"   }
  ];

  return (
    <div style={S.app}>
      <header style={S.hdr}>
        <div style={S.logo}>⚕️ MediAI</div>
        <nav style={S.nav}>
          {TABS.map((t) => (
            <button key={t.id} style={S.nb(tab === t.id)} onClick={() => setTab(t.id)}>{t.label}</button>
          ))}
        </nav>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <button style={{ ...S.btn("s"), padding: "7px 12px", fontSize: 11 }} onClick={() => setTheme(theme === "light" ? "dark" : "light")}>
            {theme === "light" ? "🌙 Dark" : "☀️ Light"}
          </button>
          <div style={{ width: 8, height: 8, borderRadius: "50%", background: backendOk ? "#27AE60" : "#E74C3C", boxShadow: backendOk ? "0 0 8px #27AE60" : "none" }} />
          <span style={{ fontSize: 12, color: "var(--text-muted)" }}>{user.username}</span>
          <button style={{ ...S.btn("s"), padding: "7px 12px", fontSize: 11 }}
            onClick={() => { setUser(null); setToken(null); }}>Logout</button>
        </div>
      </header>

      <div style={{ ...S.main, display: "block" }}>
        {tab === "home"      && <Home      user={user} backendOk={backendOk} modelAccuracy={modelAccuracy} setTab={setTab} />}
        {tab === "diagnose"  && <Diagnose  symptoms={symptoms} setSymptoms={setSymptoms} allSymptoms={allSymptoms}
                                           predictions={predictions} setPredictions={setPredictions}
                                           diagnosing={diagnosing} selected={selected} setSelected={setSelected}
                                           diagError={diagError} modelAccuracy={modelAccuracy} runDiagnosis={runDiagnosis} />}
        {tab === "chat"      && <Chat      messages={messages} setMessages={setMessages} chatInput={chatInput}
                                           setChatInput={setChatInput} typing={typing} setTyping={setTyping}
                                           chatEnd={chatEnd} token={token} />}
        {tab === "hospitals" && <Hospitals locStatus={locStatus} hospitals={hospitals} findHospitals={findHospitals} location={location} activeCategory={activeCategory} setActiveCategory={setActiveCategory} />}
        {tab === "history"   && <History   token={token} setTab={setTab} />}
      </div>

      <footer style={{ textAlign: "center", padding: "14px 24px", borderTop: "var(--border-muted)", fontSize: 11, color: "var(--text-muted)" }}>
        ⚕️ MediAI — Powered by Random Forest + SVM + Gradient Boosting | MongoDB Database | For informational purposes only
      </footer>
    </div>
  );
}