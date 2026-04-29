"""
MediAI - Flask Backend with MongoDB Database
Real ML-powered disease prediction API
Database: MongoDB (local) - mongodb://localhost:27017
"""

import json, pickle, hashlib, uuid, datetime, os, requests, math
from dotenv import load_dotenv

# Load API Keys from .env if present
load_dotenv()

import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# ── MongoDB Connection ─────────────────────────────────────────────────────────
print("Connecting to MongoDB...")
try:
    client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=3000)
    client.admin.command("ping")
    db = client["mediapp"]

    # Collections
    users_col     = db["users"]
    sessions_col  = db["sessions"]
    diagnoses_col = db["diagnoses"]
    chats_col     = db["chats"]
    hospitals_col = db["hospitals"]

    # Indexes for faster queries
    users_col.create_index("email", unique=True)
    sessions_col.create_index("token", unique=True)
    sessions_col.create_index("created_at", expireAfterSeconds=86400)  # auto-delete after 24hrs

    # Seed mock hospitals if empty
    if hospitals_col.count_documents({}) == 0:
        print("Seeding MongoDB with mock hospitals...")
        hospitals_col.insert_many([
            {"id": 1, "name": "City General", "category": "General", "rating": 4.5, "distance": "0.8 km", "beds": 450, "emergency": True},
            {"id": 2, "name": "Clear Vision", "category": "Eye", "rating": 4.8, "distance": "1.2 km", "beds": 50, "emergency": False},
            {"id": 3, "name": "Smile Studio", "category": "Dental", "rating": 4.9, "distance": "2.1 km", "beds": 10, "emergency": False},
            {"id": 4, "name": "Advanced Heart Center", "category": "Cardiology", "rating": 4.7, "distance": "3.5 km", "beds": 120, "emergency": True},
            {"id": 5, "name": "Hearing & ENT Specialists", "category": "ENT", "rating": 4.6, "distance": "4.2 km", "beds": 30, "emergency": False}
        ])

    print("✅ MongoDB connected! Database: mediapp")
    MONGO_OK = True

except ConnectionFailure:
    print("⚠️  MongoDB not reachable — using in-memory fallback")
    MONGO_OK = False
    # Fallback in-memory storage
    USERS_MEM     = {}
    SESSIONS_MEM  = {}
    DIAGNOSES_MEM = []
    CHATS_MEM     = []

# ── Load ML Models ─────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

print("Loading ML models...")
with open(f'{BASE}/models/ensemble_model.pkl', 'rb') as f: ENSEMBLE = pickle.load(f)
with open(f'{BASE}/models/rf_model.pkl',       'rb') as f: RF       = pickle.load(f)
with open(f'{BASE}/models/svm_model.pkl',      'rb') as f: SVM      = pickle.load(f)
with open(f'{BASE}/models/label_encoder.pkl',  'rb') as f: LE       = pickle.load(f)
with open(f'{BASE}/models/metadata.json',      'r')  as f: META     = json.load(f)

SYMPTOM_INDEX    = META['symptom_index']
DISEASE_INFO     = META['disease_info']
PRECAUTIONS      = META['precautions']
REMEDIES         = META['remedies']
LIFESTYLE        = META['lifestyle']
ACCURACY         = META['accuracy']
ALL_SYMPTOMS     = META['symptoms']
DISEASE_SYMPTOMS = META['disease_symptoms']
print(f"✅ Models loaded! Diseases: {len(LE.classes_)} | Symptoms: {len(ALL_SYMPTOMS)}")

# ── Helpers ────────────────────────────────────────────────────────────────────
def hash_password(p):
    return hashlib.sha256(p.encode()).hexdigest()

def make_token():
    return str(uuid.uuid4())

def now():
    return datetime.datetime.utcnow()

def predict_disease(symptom_list):
    feat = np.zeros(len(ALL_SYMPTOMS))
    matched = []
    for s in symptom_list:
        s_clean = s.lower().strip().replace(' ', '_')
        if s_clean in SYMPTOM_INDEX:
            feat[SYMPTOM_INDEX[s_clean]] = 1
            matched.append(s_clean)
    if not matched:
        return [], []

    results = []
    for name, model in [('Random Forest', RF), ('SVM', SVM), ('Ensemble', ENSEMBLE)]:
        proba = model.predict_proba([feat])[0]
        top3  = np.argsort(proba)[::-1][:3]
        for idx in top3:
            disease = LE.classes_[idx]
            conf    = round(float(proba[idx]) * 100, 2)
            if conf > 5:
                results.append({'model': name, 'disease': disease, 'confidence': conf})

    agg = {}
    for r in results:
        d = r['disease']
        if d not in agg:
            agg[d] = {'confidences': [], 'models': []}
        agg[d]['confidences'].append(r['confidence'])
        agg[d]['models'].append(r['model'])

    final = []
    for disease, data in agg.items():
        avg_conf = round(sum(data['confidences']) / len(data['confidences']), 2)
        info     = DISEASE_INFO.get(disease, {"severity": "Unknown", "icon": "🏥", "color": "#888"})
        
        model_count = len(data['models'])
        if model_count == 3:
            severity = "High"
        elif model_count == 2:
            severity = "Moderate"
        else:
            severity = "Low"
            
        final.append({
            'disease':         disease,
            'confidence':      avg_conf,
            'severity':        severity,
            'icon':            info.get('icon', '🏥'),
            'color':           info.get('color', '#888'),
            'models_agreed':   len(data['models']),
            'precautions':     PRECAUTIONS.get(disease, ['Consult a doctor']),
            'remedies':        REMEDIES.get(disease, ['Rest and stay hydrated']),
            'lifestyle':       LIFESTYLE.get(disease, ['Healthy lifestyle']),
            'common_symptoms': DISEASE_SYMPTOMS.get(disease, [])[:6]
        })

    final.sort(key=lambda x: x['confidence'], reverse=True)
    return final[:3], matched

# ── Database Operations ────────────────────────────────────────────────────────
def db_create_user(username, email, password):
    if MONGO_OK:
        try:
            users_col.insert_one({
                "username":      username,
                "email":         email,
                "password_hash": hash_password(password),
                "created_at":    now(),
                "total_diagnoses": 0,
                "total_chats":     0
            })
            return True, None
        except Exception as e:
            if "duplicate" in str(e).lower():
                return False, "Email already registered"
            return False, str(e)
    else:
        if email in USERS_MEM:
            return False, "Email already registered"
        USERS_MEM[email] = {
            "username": username, "email": email,
            "password_hash": hash_password(password),
            "created_at": str(now())
        }
        return True, None

def db_get_user(email):
    if MONGO_OK:
        return users_col.find_one({"email": email})
    return USERS_MEM.get(email)

def db_create_session(token, email):
    if MONGO_OK:
        sessions_col.insert_one({
            "token":      token,
            "email":      email,
            "created_at": now()
        })
    else:
        SESSIONS_MEM[token] = email

def db_get_session(token):
    if MONGO_OK:
        s = sessions_col.find_one({"token": token})
        return s["email"] if s else None
    return SESSIONS_MEM.get(token)

def db_delete_session(token):
    if MONGO_OK:
        sessions_col.delete_one({"token": token})
    elif token in SESSIONS_MEM:
        del SESSIONS_MEM[token]

def db_save_diagnosis(email, record):
    if MONGO_OK:
        diagnoses_col.insert_one({**record, "email": email, "created_at": now()})
        if email:
            users_col.update_one({"email": email}, {"$inc": {"total_diagnoses": 1}})
    else:
        DIAGNOSES_MEM.append({**record, "email": email})

def db_get_history(email):
    if MONGO_OK:
        docs = list(diagnoses_col.find(
            {"email": email},
            {"_id": 0}
        ).sort("created_at", -1).limit(50))
        # Convert datetime to string
        for d in docs:
            if "created_at" in d:
                d["timestamp"] = str(d.pop("created_at"))
        return docs
    return [d for d in DIAGNOSES_MEM if d.get("email") == email]

def db_save_chat(email, messages):
    if MONGO_OK:
        chats_col.insert_one({
            "email":      email,
            "messages":   messages,
            "count":      len(messages),
            "created_at": now()
        })
        if email:
            users_col.update_one({"email": email}, {"$inc": {"total_chats": 1}})
    else:
        CHATS_MEM.append({"email": email, "count": len(messages)})

def db_get_stats():
    if MONGO_OK:
        total_users     = users_col.count_documents({})
        total_diagnoses = diagnoses_col.count_documents({})
        total_chats     = chats_col.count_documents({})

        # Top diseases pipeline
        pipeline = [
            {"$group": {"_id": "$top_prediction", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
            {"$limit": 5}
        ]
        top_diseases = [
            {"name": d["_id"], "count": d["count"]}
            for d in diagnoses_col.aggregate(pipeline)
            if d["_id"]
        ]

        # Severity distribution
        severity_dist = {}
        for level in ["Low", "Moderate", "High"]:
            matching_diseases = [
                k for k, v in DISEASE_INFO.items()
                if v.get("severity") == level
            ]
            severity_dist[level] = diagnoses_col.count_documents(
                {"top_prediction": {"$in": matching_diseases}}
            )

        return {
            "total_users":          total_users,
            "total_diagnoses":      total_diagnoses,
            "total_chats":          total_chats,
            "top_diseases":         top_diseases,
            "severity_distribution": severity_dist,
            "model_accuracy":       ACCURACY,
            "db_status":            "MongoDB ✅"
        }
    else:
        return {
            "total_users":     len(USERS_MEM),
            "total_diagnoses": len(DIAGNOSES_MEM),
            "total_chats":     len(CHATS_MEM),
            "top_diseases":    [],
            "db_status":       "In-Memory (MongoDB offline)"
        }

# ── HTTP Handler ───────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args): pass  # suppress logs

    def send_json(self, data, status=200):
        body = json.dumps(data, default=str).encode()
        self.send_response(status)
        self.send_header('Content-Type',                        'application/json')
        self.send_header('Content-Length',                      len(body))
        self.send_header('Access-Control-Allow-Origin',         '*')
        self.send_header('Access-Control-Allow-Methods',        'GET,POST,OPTIONS,DELETE')
        self.send_header('Access-Control-Allow-Headers',        'Content-Type, Authorization')
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_json({})

    def get_body(self):
        length = int(self.headers.get('Content-Length', 0))
        return json.loads(self.rfile.read(length)) if length else {}

    def get_user_from_token(self):
        auth  = self.headers.get('Authorization', '')
        token = auth.replace('Bearer ', '').strip()
        if not token:
            return None, None
        email = db_get_session(token)
        if not email:
            return None, None
        user = db_get_user(email)
        return email, user

    # ── POST ──────────────────────────────────────────────────────────────────
    def do_POST(self):
        path = urlparse(self.path).path
        body = self.get_body()

        # Register
        if path == '/api/register':
            email    = body.get('email',    '').lower().strip()
            username = body.get('username', '').strip()
            password = body.get('password', '')
            if not email or not password or not username:
                return self.send_json({'error': 'All fields are required'}, 400)
            if len(password) < 6:
                return self.send_json({'error': 'Password must be at least 6 characters'}, 400)
            ok, err = db_create_user(username, email, password)
            if not ok:
                return self.send_json({'error': err}, 400)
            token = make_token()
            db_create_session(token, email)
            print(f"✅ New user registered: {email}")
            return self.send_json({'token': token, 'username': username, 'email': email})

        # Login
        if path == '/api/login':
            email    = body.get('email',    '').lower().strip()
            password = body.get('password', '')
            user     = db_get_user(email)
            if not user or user['password_hash'] != hash_password(password):
                # Auto-register for demo
                if email and password:
                    username = email.split('@')[0]
                    db_create_user(username, email, password)
                    token = make_token()
                    db_create_session(token, email)
                    return self.send_json({'token': token, 'username': username, 'email': email})
                return self.send_json({'error': 'Invalid email or password'}, 401)
            token = make_token()
            db_create_session(token, email)
            print(f"✅ User logged in: {email}")
            return self.send_json({'token': token, 'username': user['username'], 'email': email})

        # Logout
        if path == '/api/logout':
            auth  = self.headers.get('Authorization', '')
            token = auth.replace('Bearer ', '').strip()
            db_delete_session(token)
            return self.send_json({'message': 'Logged out successfully'})

        # Predict
        if path == '/api/predict':
            symptoms = body.get('symptoms', [])
            if not symptoms:
                return self.send_json({'error': 'No symptoms provided'}, 400)

            predictions, matched = predict_disease(symptoms)
            if not predictions:
                return self.send_json({
                    'error': 'No matching symptoms found. Try: fever, headache, cough, fatigue'
                }, 400)

            email, user = self.get_user_from_token()
            record = {
                'id':              str(uuid.uuid4())[:8],
                'timestamp':       str(now()),
                'symptoms':        symptoms,
                'matched_symptoms': matched,
                'top_prediction':  predictions[0]['disease'],
                'confidence':      predictions[0]['confidence'],
                'severity':        predictions[0]['severity'],
                'model_accuracy':  ACCURACY
            }
            db_save_diagnosis(email, record)
            print(f"🔬 Diagnosis: {predictions[0]['disease']} ({predictions[0]['confidence']}%) for {email or 'guest'}")

            return self.send_json({
                'predictions':          predictions,
                'matched_symptoms':     matched,
                'total_symptoms_checked': len(symptoms),
                'model_accuracy':       ACCURACY,
                'record_id':            record['id']
            })

        # Save chat
        if path == '/api/chat/save':
            email, user = self.get_user_from_token()
            messages    = body.get('messages', [])
            db_save_chat(email, messages)
            return self.send_json({'saved': True})

        # Chat API
        if path == '/api/chat':
            messages = body.get('messages', [])
            if not messages:
                return self.send_json({'error': 'Messages required'}, 400)
            
            # Print for logging purposes to ensure we received the request
            print(f"📥 Received Chat Request: {messages[-1]}")
            
            raw_msg = messages[-1].get('content', '')
            
            api_key = os.getenv("GEMINI_API_KEY")
            
            # Attempt to use Gemini AI first
            if api_key:
                try:
                    from google import genai
                    from google.genai import types
                    
                    client = genai.Client(api_key=api_key)
                    
                    system_instruction = f"""You are MediAI, a helpful, compassionate, and expert medical health assistant.
Answer health-related questions clearly and responsibly using a natural, conversational tone.
Provide general medical guidance, possible causes, and precautions.
Always recommend consulting a doctor for serious symptoms.
Try giving concise answers with bullet points and emojis where helpful!

You have access to our internal ML diagnostic model that covers {len(DISEASE_INFO)} diseases and {len(ALL_SYMPTOMS)} recognizable symptoms.
When a user asks about diseases or symptoms, provide scientifically accurate details."""

                    # Format history to Gemini specification
                    gemini_history = []
                    for m in messages[:-1]:
                        gemini_role = 'user' if m.get('role') == 'user' else 'model'
                        gemini_history.append(types.Content(role=gemini_role, parts=[types.Part.from_text(text=m.get('content', ''))]))

                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=gemini_history + [messages[-1].get('content', '')],
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.7
                        ),
                    )
                    
                    print("🧠 Gemini AI Response Generated Successfully!")
                    return self.send_json({'response': response.text})
                except Exception as e:
                    print(f"⚠️ Gemini API Error: {e}")
                    # Auto fallback to rule-based engine if Gemini errors out
                    pass
            
            print("⚠️ Falling back to rule-based NLP Matcher (No API Key or Request Failed)")
            # --- FALLBACK NLP LOGIC ---
            last_msg = raw_msg.lower().replace('head ache', 'headache')
            
            if 'dengue' in last_msg:
                return self.send_json({'response': "Common symptoms of Dengue fever include high fever, severe headache, joint and muscle pain, fatigue, nausea, vomiting, and skin rash. If you suspect dengue, please consult a doctor immediately."})
            if 'malaria' in last_msg:
                return self.send_json({'response': "Malaria symptoms usually include fever, chills, head/muscle aches, and tiredness, sometimes vomiting. Please see a doctor to get tested if you suspect Malaria!"})
            if 'dizzy' in last_msg or 'nauseous' in last_msg or 'vertigo' in last_msg:
                return self.send_json({'response': "Feeling dizzy and nauseous can be caused by dehydration, low blood sugar, food poisoning, vertigo, or infections. Drink plenty of fluids, avoid sudden movements, and rest."})
            if 'vomit' in last_msg or 'puke' in last_msg:
                return self.send_json({'response': "Vomiting can occur due to food poisoning, stomach infection, dehydration, or indigestion. Drink small amounts of water."})
            if 'tired' in last_msg or 'fatigue' in last_msg or 'lazy' in last_msg:
                return self.send_json({'response': "Fatigue could be a sign of poor sleep, stress, dehydration, poor diet, or anemia. Ensure you get enough rest."})
            if 'fever' in last_msg:
                return self.send_json({'response': "A fever is usually a sign that your body is fighting an infection. Make sure to rest, stay hydrated, and try taking an over-the-counter fever reducer if needed."})
            if 'stomach' in last_msg or 'belly' in last_msg:
                return self.send_json({'response': "Stomach pain can have many causes including indigestion, gas, food allergies, or infections. Eat light, bland foods."})

            matched_symptoms = [s for s in ALL_SYMPTOMS if s.replace('_', ' ') in last_msg and len(s) > 3]
            if matched_symptoms:
                predictions, _ = predict_disease(matched_symptoms)
                if predictions:
                    top = predictions[0]
                    disease = top.get('disease', 'an unknown condition')
                    precs = ", ".join(top.get('precautions', []))
                    resp_text = f"Based on your symptoms, this could be indicative of **{disease}**.\n\n**Suggested Precautions:** {precs}."
                    return self.send_json({'response': resp_text})

            return self.send_json({'response': "I am your health assistant. I can help answer questions regarding specific diseases or symptoms! However, my advanced AI logic seems offline right now!"})

    # ── GET ───────────────────────────────────────────────────────────────────
    def do_GET(self):
        path = urlparse(self.path).path

        # Health check
        if path == '/api/health':
            return self.send_json({
                'status':        'running',
                'models_loaded': True,
                'diseases':      len(LE.classes_),
                'symptoms':      len(ALL_SYMPTOMS),
                'accuracy':      ACCURACY,
                'database':      'MongoDB ✅' if MONGO_OK else 'In-Memory ⚠️'
            })

        # All symptoms list
        if path == '/api/symptoms':
            return self.send_json({'symptoms': ALL_SYMPTOMS})

        # Admin stats
        if path == '/api/stats':
            return self.send_json(db_get_stats())

        # User diagnosis history
        if path == '/api/history':
            email, user = self.get_user_from_token()
            if not email:
                return self.send_json({'error': 'Unauthorized'}, 401)
            history = db_get_history(email)
            return self.send_json({'history': history})

        # User profile
        if path == '/api/profile':
            email, user = self.get_user_from_token()
            if not user:
                return self.send_json({'error': 'Unauthorized'}, 401)
            return self.send_json({
                'username':        user.get('username'),
                'email':           user.get('email'),
                'total_diagnoses': user.get('total_diagnoses', 0),
                'total_chats':     user.get('total_chats', 0),
                'member_since':    str(user.get('created_at', ''))
            })

        # Get Hospitals with Category Filter
        if path == '/api/hospitals':
            # 1. Parse query parameters
            query_components = parse_qs(urlparse(self.path).query)
            category_filter = query_components.get('category', ['All'])[0]
            lat_str = query_components.get('lat', [None])[0]
            lng_str = query_components.get('lng', [None])[0]
            print(f"[Backend] Received Category request: '{category_filter}', Lat: {lat_str}, Lng: {lng_str}")
            
            if not lat_str or not lng_str:
                return self.send_json({'error': 'Missing latitude or longitude'}, 400)
                
            try:
                lat = float(lat_str)
                lng = float(lng_str)
            except ValueError:
                return self.send_json({'error': 'Invalid coordinates'}, 400)

            # 2. Query Overpass API for all medical facilities (5000 meter radius)
            radius = 5000
            overpass_query = f"""
            [out:json];
            (
              node["amenity"="hospital"](around:{radius},{lat},{lng});
              node["amenity"="clinic"](around:{radius},{lat},{lng});
              node["amenity"="doctors"](around:{radius},{lat},{lng});
              node["amenity"="dentist"](around:{radius},{lat},{lng});
              way["amenity"="hospital"](around:{radius},{lat},{lng});
              way["amenity"="clinic"](around:{radius},{lat},{lng});
              way["amenity"="dentist"](around:{radius},{lat},{lng});
            );
            out center;
            """
            
            try:
                response = requests.get("https://overpass-api.de/api/interpreter", params={'data': overpass_query}, timeout=10)
                response.raise_for_status()
                data = response.json()
            except Exception as e:
                print(f"[Backend] Overpass request failed: {e}")
                return self.send_json({'error': 'Failed to fetch nearby facilities'}, 500)
                
            # 3. Helper: Haversine distance
            def calc_distance(lat1, lon1, lat2, lon2):
                R = 6371 # km
                dlat = math.radians(lat2 - lat1)
                dlon = math.radians(lon2 - lon1)
                a = math.sin(dlat/2) * math.sin(dlat/2) + \
                    math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
                    math.sin(dlon/2) * math.sin(dlon/2)
                c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
                return round(R * c, 1)

            # 4. Helper: Classify Hospital Category
            def classify_hospital(name):
                name = name.lower()
                if any(word in name for word in ["eye", "vision", "optic", "ophthalm"]):
                    return "Eye"
                elif any(word in name for word in ["dental", "tooth", "smile", "dent"]):
                    return "Dental"
                elif any(word in name for word in ["ent", "ear", "nose", "throat", "hearing"]):
                    return "ENT"
                elif any(word in name for word in ["cardio", "heart"]):
                    return "Cardiology"
                else:
                    return "General"

            # 5. Format and Filter results (SMART FILTERING)
            hospitals = []
            
            for element in data.get('elements', []):
                tags = element.get('tags', {})
                name = tags.get('name')
                if not name: continue
                
                h_lat = element.get('lat') or element.get('center', {}).get('lat')
                h_lon = element.get('lon') or element.get('center', {}).get('lon')
                if not h_lat or not h_lon: continue
                
                cat_display = classify_hospital(name)
                dist = calc_distance(lat, lng, h_lat, h_lon)
                
                hospitals.append({
                    "id": element.get('id'),
                    "name": name,
                    "distance": f"{dist} km",
                    "distNum": dist,
                    "beds": int(tags.get('capacity', 50)),
                    "rating": round(4.0 + (element.get('id', 0) % 10) / 10.0, 1), 
                    "category": cat_display,
                    "type": tags.get('amenity', 'clinic').title(),
                    "emergency": tags.get('emergency') == 'yes' or tags.get('amenity') == 'hospital',
                    "lat": h_lat,
                    "lon": h_lon
                })
            
            # 6. Apply Filter and Sort
            if category_filter.lower() != "all":
                hospitals = [h for h in hospitals if h["category"].lower() == category_filter.lower()]
                
            hospitals.sort(key=lambda x: x['distNum'])
            hospitals = hospitals[:15]

            return self.send_json({'hospitals': hospitals})

        return self.send_json({'error': 'Endpoint not found'}, 404)

# ── Start Server ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port   = 5000
    server = HTTPServer(('0.0.0.0', port), Handler)
    print(f"""
╔══════════════════════════════════════════════╗
║       MediAI Backend Server Running          ║
║  URL      : http://localhost:{port}             ║
║  Database : {'MongoDB ✅' if MONGO_OK else 'In-Memory ⚠️ '}                  ║
║  Diseases : {len(LE.classes_)}  |  Symptoms : {len(ALL_SYMPTOMS)}          ║
║  RF: {ACCURACY['random_forest']*100:.1f}%  SVM: {ACCURACY['svm']*100:.1f}%  Ensemble: {ACCURACY['ensemble']*100:.1f}%   ║
╚══════════════════════════════════════════════╝
Press Ctrl+C to stop the server
""")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Server stopped.")
        if MONGO_OK:
            client.close()
            print("✅ MongoDB connection closed.")