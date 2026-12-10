# Voicify API Deployment to Render (Free Tier)

This is a lightweight ONNX-based API for Render's free tier (512 MB RAM).

## What's Included
- 5 ONNX-converted voice detection models (matches PyTorch scores exactly)
- FastAPI server `/api/analyze` endpoint
- No PyTorch or Whisper required (much smaller footprint)
- ~100 MB total size

## Prerequisites
1. **Render account** - create one at https://render.com
2. **This folder** pushed to GitHub

## Deployment Steps

### 1. Push to GitHub
```bash
cd voicify_render_deploy
git init
git add .
git commit -m "Voicify ONNX API for Render"
git remote add origin https://github.com/YOUR_USERNAME/voicify-onnx-api
git push -u origin main
```

### 2. Deploy on Render
1. Go to https://dashboard.render.com
2. Click **New +** → **Web Service**
3. Select **Deploy an existing repository**
4. Connect to your GitHub and select `voicify-onnx-api`
5. Configure:
   - **Name**: `voicify-api`
   - **Environment**: Docker
   - **Build Command**: (leave empty)
   - **Start Command**: (leave empty)
   - **Plan**: Free
6. Click **Deploy**
7. Wait 5-10 minutes for the build
8. Copy the **Service URL** (looks like `https://voicify-api.onrender.com`)

### 3. Test the API
```bash
curl -X POST https://voicify-api.onrender.com/api/health
```

You should get: `{"status":"ok","version":"v14-onnx"}`

### 4. Deploy Frontend to Vercel
In your frontend folder:
```bash
npx vercel --prod \
  --env FASTAPI_URL=https://voicify-api.onrender.com
```

## API Endpoints

### POST /api/analyze
Upload audio file (WAV, MP3, OGG, OPUS, M4A) and get the score.

**Request:**
```
Content-Type: multipart/form-data
file: <audio file>
```

**Response:**
```json
{
  "score": 0.9256,
  "decision": "fake",
  "threshold": 0.3295,
  "uncertain_band": [0.25, 0.45],
  "risk_level": "high",
  "model_scores": [0.92, 0.95, 0.91, 0.94, 0.90],
  "segment_scores": [0.92, 0.94, 0.91],
  "duration_sec": 3.0,
  "model_version": "v14-loso-ensemble"
}
```

### GET /api/health
Health check endpoint.

## Notes
- **Free tier sleep**: Render's free tier spins down after 15 minutes of inactivity. First request will take ~30 seconds to wake up.
- **No text check online**: The Beta text check (Whisper) stays local in your frontend, not deployed.
- **Models are frozen**: All 5 fold models are v14; thresholds and uncertain bands are fixed from training.
