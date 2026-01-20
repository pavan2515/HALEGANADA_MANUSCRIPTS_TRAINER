
```md
# 🧠 Kannada OCR Enhanced (ResNet50 / Swin Transformer)

This project is a **web-based Kannada OCR Training + Prediction system**.

✅ Features:
- ✏️ Draw Mode (canvas handwriting)
- 📤 Upload Mode (upload manuscript image)
- 📋 Ctrl + V paste image support
- 🔤 Character selection grids (vowels, consonants, numbers)
- 🏺 Hale Kannada tab + ancient characters + CV combos
- 🔨 Combo Builder (combine consonant + vowel-sign)
- 📁 Batch Training (train many images for one character)
- 📊 Stats + Training history panel
- 🔁 Backbone switch: ResNet50 / Swin Transformer
- ⚙️ Epoch slider control

---

## ✅ Folder Structure (Recommended)

```

kannada-ocr-enhanced/
│
├── app.py
├── requirements.txt   (optional)
│
├── templates/
│   └── index.html     (your full HTML code)
│
├── static/
│   ├── css/           (optional if separated)
│   ├── js/            (optional if separated)
│   └── assets/        (images/icons if any)
│
├── models/
│   ├── resnet_model.pth        (saved weights)
│   ├── swin_model.pth          (saved weights)
│   └── vocab.json              (label mapping)
│
├── data/
│   ├── samples/                (optional training samples)
│   └── batch_uploads/          (optional)
│
└── README.md

````

✅ Important:
- Keep your HTML inside **templates/index.html**
- Flask will automatically serve it when you open:
  `http://127.0.0.1:5000/`

---

## ✅ Requirements

- Python 3.9+ recommended
- Flask backend
- Torch / torchvision (for ResNet & Swin models)

---

## ✅ Install Dependencies (pip)

```bash
pip install flask flask-cors numpy pillow opencv-python
pip install torch torchvision torchaudio
pip install timm
pip install scikit-learn
````

✅ Optional (recommended):

```bash
pip install tqdm matplotlib
```

---

## ✅ How to Run the Project

### 1️⃣ Start Backend (Flask)

Go to project folder (where `app.py` exists):

```bash
python app.py
```

It will start like:

```
Running on http://127.0.0.1:5000/
```

---

### 2️⃣ Open Web UI

Open this in browser:

```bash
http://127.0.0.1:5000/
```

---

# ✅ How to Use the HTML Page (Full Guide)

---

## 🔁 Architecture Switch (ResNet50 / Swin Transformer)

On top of main panel you will see:

* ✅ ResNet50
* ✅ Swin Transformer

Click any one.
Frontend sends:

* `POST /switch_backbone`

Then updates:

* stats
* history
* backbone status text

---

## ⚙️ Epoch Slider (Training Control)

Set training epochs using slider:

* Min: 1
* Max: 50

Frontend sends epochs inside training request:

* `epochs: currentEpochs`

---

## ✏️ Draw Mode (Canvas)

### ✅ Steps:

1. Click **Draw Mode**
2. Draw Kannada letter inside canvas
3. Select character from Training Panel OR type in Character input
4. Click **Train** or **Predict**

---

## 📤 Upload Mode (Image Upload)

### ✅ Steps:

1. Click **Upload Mode**
2. Click upload box
3. Select image (PNG/JPG/JPEG)

✅ Uploaded image will display in upload mode UI itself.

---

## 📋 Paste Image (Ctrl+V)

✅ Supports pasting images directly into canvas:

Steps:

1. Copy an image (screenshot/snipping tool)
2. Press `Ctrl + V`
3. Image loads automatically

---

## 🔤 Character Selection (Training Panel)

### Basic Tab

Includes:

* vowels
* consonants
* numbers

✅ click any character → fills Character input.

---

## 🏺 Hale Kannada Tab

Includes:

* hale vowels
* hale consonants
* hale CV combos (consonant + matra)

Used for ancient manuscript OCR.

---

## 🔨 Combo Tab (Character Builder)

Build combos like:

* ಕ + ಾ = ಕಾ
* ತ + ೀ = ತೀ

Steps:

1. Click consonant
2. Click vowel sign
3. Combination shows in display
4. Click ✅ Use Combination → fills Character input

---

## 📁 Batch Training Tab

Train multiple images for one character.

Steps:

1. Choose folder / multi-images
2. Enter Kannada character (or quick select)
3. Click **Train All Images**
4. Progress bar shows training status

Frontend loops through all images and calls:

* `POST /train`

---

## 📊 History Tab

Shows:

* trained character
* preprocess method
* backbone
* epochs
* loss

Backend endpoint:

* `GET /history`

---

## 🎯 Train (Single)

Backend endpoint:

* `POST /train`

Sends:

* character
* base64 image
* preprocess method
* epochs

---

## 🔮 Predict

Backend endpoint:

* `POST /predict`

Returns:

* predicted character
* confidence
* top-3 predictions

---

## 💾 Save Model

Backend endpoint:

* `POST /save`

Saves:

* model weights
* vocabulary mapping

---

## ✅ Keyboard Shortcuts

* `Ctrl + Enter` → Train
* `Ctrl + P` → Predict
* `Ctrl + K` → Clear

---

## ✅ Backend API Endpoints Used

Frontend uses:

* `POST /train`
* `POST /predict`
* `GET /stats`
* `GET /history`
* `POST /switch_backbone`
* `POST /save`

