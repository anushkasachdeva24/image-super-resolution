# Image Super Resolution

A full-stack web application that enhances image quality using **SRCNN**
(Super-Resolution Convolutional Neural Network). Upload an image, run it
through the model, and compare the result against the original using
PSNR and SSIM — right in the browser.

**Stack:** React (Vite) + Tailwind CSS + Axios · FastAPI + PyTorch + OpenCV

---

## How it works

SRCNN doesn't take a small image and make it bigger — it takes a **blurry
image and sharpens it**. So the pipeline works like this:

1. The uploaded image is treated as the "ground truth" high-resolution image.
2. It's downscaled, then upscaled back to its original size using bicubic
   interpolation — this simulates a low-resolution input of the same size.
3. The blurry input is passed through the 3-layer SRCNN network, which
   learns to sharpen it.
4. The enhanced output is compared against the original upload to compute
   **PSNR** (Peak Signal-to-Noise Ratio) and **SSIM** (Structural Similarity
   Index) — the two standard metrics for evaluating super-resolution quality.

This is the same evaluation setup used in the original SRCNN paper
(Dong et al., 2015).

> **Note:** The model ships with randomly initialized weights (no
> pretrained checkpoint is included). The full pipeline — preprocessing,
> inference, postprocessing, metrics — is fully functional out of the box.
> See [Training your own weights](#training-your-own-weights-optional) to
> get sharper results.

---

## Project structure

```
image-super-resolution/
├── backend/
│   ├── app/
│   │   ├── main.py         # FastAPI app, CORS, /enhance endpoint
│   │   ├── model.py        # SRCNN architecture (PyTorch)
│   │   ├── inference.py    # Loads model, runs the enhancement pipeline
│   │   └── utils.py        # Validation, preprocessing, PSNR/SSIM
│   ├── models/              # Place a trained srcnn.pth here (optional)
│   └── requirements.txt
│
└── frontend/
    └── src/
        ├── components/      # Navbar, Footer, ImageUpload, Spinner, ResultsDisplay
        ├── pages/           # Home.jsx
        ├── services/        # api.js (Axios)
        └── App.jsx
```

---

## Getting started

### Prerequisites

- Python 3.10+
- Node.js 18+

### 1. Backend setup

```bash
cd backend
python -m venv venv

# Activate the virtual environment
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

The API will be running at `http://localhost:8000`.
Interactive API docs are available at `http://localhost:8000/docs`.

### 2. Frontend setup

Open a new terminal:

```bash
cd frontend
npm install

# Optional: copy .env.example to .env if your backend runs on a different URL
cp .env.example .env

npm run dev
```

The app will be running at `http://localhost:5173`.

### 3. Use the app

1. Open `http://localhost:5173` in your browser.
2. Upload a JPEG or PNG image.
3. Click **Enhance Image**.
4. View the original vs. enhanced comparison, PSNR/SSIM, and processing time.
5. Click **Download Enhanced Image** to save the result.

---

## API reference

### `POST /enhance`

Accepts a multipart form upload and returns the enhanced image with metrics.

**Request:** `multipart/form-data` with a `file` field (JPEG or PNG, max 10 MB)

**Response:**
```json
{
  "original_image": "base64-encoded PNG",
  "enhanced_image": "base64-encoded PNG",
  "psnr": 5.08,
  "ssim": 0.0008,
  "processing_time_seconds": 0.049
}
```

**Errors:**
| Status | Reason |
|---|---|
| `400` | Unsupported file type, file too large, or unreadable file |
| `422` | No file provided |
| `500` | Inference failure |

---

## Training your own weights (optional)

The model architecture in `backend/app/model.py` matches the original
SRCNN paper (9-1-5 kernel sizes, 64/32 filters). To get meaningfully
sharper output:

1. Train on a super-resolution dataset such as **Set5**, **Set14**, or
   **DIV2K**, using the same low-res simulation approach found in
   `utils.simulate_low_resolution()` to generate training pairs.
2. Save the trained weights as `backend/models/srcnn.pth`
   (`torch.save(model.state_dict(), "srcnn.pth")`).
3. Restart the backend — `inference.py` automatically loads the checkpoint
   if it's present, and falls back to random weights if it isn't.

---

## Tech stack

**Frontend:** React (Vite), Tailwind CSS, Axios
**Backend:** FastAPI, PyTorch, OpenCV, Pillow, scikit-image
**Model:** SRCNN (Dong et al., 2015)
