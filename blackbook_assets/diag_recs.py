import time, os
import api
from google import genai
from google.genai import types

p = api.PatientInput(
    age=57, gender=1, bmi=26.5, hba1c_v1=7.4, glucose_v1=195, bp_v1=132,
    metformin_v1=1, sulfonylurea_v1=0, dpp4_v1=0, sglt2_v1=0, insulin_v1=0,
    adherence=0, diet=0, exercise=0
)
t0 = time.time()
ev = api.recommendation_evidence(p)
print(f"recommendation_evidence took: {time.time()-t0:.2f}s")

key = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=15000))
for m in ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-2.5-flash"]:
    tm = time.time()
    try:
        r = client.models.generate_content(
            model=m,
            contents='Say ok in JSON: {"ok": true}',
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        print(f"Model {m}: SUCCESS in {time.time()-tm:.2f}s -> {r.text[:60]}")
    except Exception as e:
        print(f"Model {m}: FAILED in {time.time()-tm:.2f}s -> {type(e).__name__} code={getattr(e, 'code', None)}: {e}")

t1 = time.time()
try:
    res = api.ai_recommendations(p)
    print(f"Full api.ai_recommendations took: {time.time()-t1:.2f}s, count={len(res.get('recommendations', []))}")
except Exception as e:
    print(f"Full api.ai_recommendations FAILED in {time.time()-t1:.2f}s -> {e}")

