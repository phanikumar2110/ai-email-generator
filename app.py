import os
import requests
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Load .env when running locally; Replit uses environment variables set in secrets.
load_dotenv()

app = Flask(__name__)

# Configuration: model endpoint (change if needed)
HF_MODEL = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"

HF_API_KEY = os.getenv("HF_API_KEY")  # set in Replit secrets
if not HF_API_KEY:
    print("WARNING: HF_API_KEY not found. Add your Hugging Face token to environment variables (Replit Secrets).")

HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"} if HF_API_KEY else {}

def query_hf(prompt, max_new_tokens=250, temperature=0.7):
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature
        }
    }
    try:
        resp = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        # Return a dict the template can show
        return {"error": str(e), "status_code": getattr(e, 'response', None).status_code if hasattr(e, 'response') else None}

@app.route("/", methods=["GET", "POST"])
def home():
    generated = None
    error = None
    if request.method == "POST":
        email_type = request.form.get("email_type", "").strip() or "General"
        tone = request.form.get("tone", "").strip() or "Neutral"
        key_points = request.form.get("key_points", "").strip()
        variations = int(request.form.get("variations", 1))
        max_tokens = int(request.form.get("max_tokens", 250))

        # Construct a clear prompt asking for n variations separated clearly
        prompt = f"""You are a professional email writer. Produce {variations} distinct variations of a {tone} {email_type} email.
For each variation, follow this exact structure:
Subject line:
Greeting:
Body:
Closing:
Signature:

Include these points: {key_points}

Number each variation like "Variation 1:", separate variations with "===VAR===" so they are easy to split.
Keep each variation under ~200 words.
"""
        result = query_hf(prompt, max_new_tokens=max_tokens, temperature=0.7)

        # Parse result
        if isinstance(result, list) and result and "generated_text" in result[0]:
            raw = result[0]["generated_text"]
            # Try splitting by our separator
            parts = [p.strip() for p in raw.split("===VAR===") if p.strip()]
            if len(parts) >= 1:
                generated = parts
            else:
                generated = [raw]
        else:
            # Error from HF or unexpected response
            error = result if isinstance(result, dict) else str(result)

    return render_template("index.html", generated=generated, error=error)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # Listen on 0.0.0.0 so Replit exposes the webview
    app.run(host="0.0.0.0", port=port, debug=True)