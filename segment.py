# ==========================================
# SIMPLE TESSERACT WORD EXTRACTION
# Let Tesseract do ALL the work
# ==========================================

# Install:
# !apt-get install -y tesseract-ocr tesseract-ocr-kan
# !pip install gradio opencv-python pytesseract pillow numpy

import gradio as gr
import cv2
import numpy as np
from PIL import Image
import pytesseract
import zipfile
import json
from pathlib import Path
from collections import defaultdict

def simple_preprocess(image_np):
    """Just grayscale and denoise - that's it."""
    if len(image_np.shape) == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_np.copy()

    # Light denoise
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

    return denoised

def extract_words_tesseract(image_np, language='kan', psm='3'):
    """
    Use Tesseract to detect and extract ALL words.
    PSM 3 = Fully automatic page segmentation
    PSM 4 = Single column of text
    PSM 6 = Uniform block of text
    """
    try:
        # Simple preprocessing
        gray = simple_preprocess(image_np)

        # Get word-level data from Tesseract
        config = f'--psm {psm}'
        data = pytesseract.image_to_data(
            gray,
            lang=language,
            config=config,
            output_type=pytesseract.Output.DICT
        )

        # Organize by lines
        lines_dict = defaultdict(list)

        n_boxes = len(data['text'])
        word_count = 0

        for i in range(n_boxes):
            # Only process word-level data
            if int(data['level'][i]) != 5:  # Level 5 = word
                continue

            text = data['text'][i].strip()
            conf = int(data['conf'][i])

            # Skip empty or very low confidence
            if not text or conf < -1:
                continue

            x = int(data['left'][i])
            y = int(data['top'][i])
            w = int(data['width'][i])
            h = int(data['height'][i])

            # Skip tiny boxes
            if w < 5 or h < 5:
                continue

            line_num = int(data['line_num'][i])
            block_num = int(data['block_num'][i])

            # Extract word image from grayscale
            word_img = gray[y:y+h, x:x+w]

            if word_img.size == 0:
                continue

            # Add padding
            pad = 10
            word_padded = cv2.copyMakeBorder(
                word_img, pad, pad, pad, pad,
                cv2.BORDER_CONSTANT, value=255
            )

            # Make it binary (black on white)
            _, word_binary = cv2.threshold(word_padded, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Ensure black text on white
            if np.mean(word_binary) < 127:
                word_binary = cv2.bitwise_not(word_binary)

            word_info = {
                'bbox': (x, y, w, h),
                'image': word_binary,
                'text': text,
                'confidence': conf,
                'line_num': line_num,
                'block_num': block_num
            }

            lines_dict[line_num].append(word_info)
            word_count += 1

        print(f"Tesseract found {word_count} words in {len(lines_dict)} lines")

        # Sort words in each line left to right
        for line_num in lines_dict:
            lines_dict[line_num].sort(key=lambda x: x['bbox'][0])

        return lines_dict, gray

    except Exception as e:
        print(f"Tesseract extraction error: {e}")
        import traceback
        traceback.print_exc()
        return {}, None

def process_manuscript(image, language='kan', psm_mode='3'):
    """
    Simple processing - let Tesseract do everything.
    """
    try:
        if image is None:
            return None, None, "⚠️ Upload an image", None

        image_np = np.array(image)
        h, w = image_np.shape[:2]
        print(f"\n{'='*50}")
        print(f"Processing {w}x{h} image")
        print(f"Language: {language}, PSM: {psm_mode}")
        print(f"{'='*50}\n")

        # Extract words using Tesseract
        lines_dict, gray = extract_words_tesseract(image_np, language, psm_mode)

        if len(lines_dict) == 0:
            msg = f"""⚠️ No words detected!

Try:
1. Different PSM mode (try 4, 6, or 11)
2. Check if Kannada language pack installed:
   apt-get install tesseract-ocr-kan
3. Verify image quality
"""
            return None, None, msg, None

        total_words = sum(len(words) for words in lines_dict.values())

        # Create visualization
        annotated = image_np.copy()
        if len(annotated.shape) == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2RGB)

        # Colors for different lines
        colors = [
            (255, 50, 50), (50, 255, 50), (50, 50, 255),
            (255, 255, 50), (255, 50, 255), (50, 255, 255)
        ]

        # Draw boxes
        for line_num in sorted(lines_dict.keys()):
            words = lines_dict[line_num]
            color = colors[line_num % len(colors)]

            for word in words:
                x, y, w, h = word['bbox']
                cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)

        # Grayscale display
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) if gray is not None else annotated

        # Save files
        output_dir = Path('kannada_words')
        output_dir.mkdir(exist_ok=True)

        for f in output_dir.glob('*'):
            f.unlink()

        # Save words
        metadata = []

        for line_num in sorted(lines_dict.keys()):
            words = lines_dict[line_num]

            for word_idx, word in enumerate(words):
                filename = f"line{line_num:02d}_word{word_idx:03d}.png"
                filepath = output_dir / filename

                cv2.imwrite(str(filepath), word['image'])

                metadata.append({
                    'line': line_num,
                    'word_in_line': word_idx,
                    'filename': filename,
                    'bbox': [int(v) for v in word['bbox']],
                    'text': word['text'],
                    'confidence': word['confidence']
                })

        # Metadata
        with open(output_dir / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        # Line summary
        line_summary = {}
        for line_num in sorted(lines_dict.keys()):
            words = lines_dict[line_num]
            line_text = ' '.join([w['text'] for w in words])
            avg_conf = int(np.mean([w['confidence'] for w in words if w['confidence'] > 0]))

            line_summary[f"line_{line_num:02d}"] = {
                'word_count': len(words),
                'text': line_text,
                'avg_confidence': avg_conf
            }

        with open(output_dir / 'lines_summary.json', 'w', encoding='utf-8') as f:
            json.dump(line_summary, f, ensure_ascii=False, indent=2)

        # Save images
        cv2.imwrite(str(output_dir / 'annotated.jpg'),
                   cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if gray is not None:
            cv2.imwrite(str(output_dir / 'preprocessed.jpg'), gray)

        # ZIP
        zip_path = 'kannada_words.zip'
        with zipfile.ZipFile(zip_path, 'w') as zipf:
            for file in output_dir.glob('*'):
                zipf.write(file, arcname=file.name)

        # Stats
        stats = f"""✅ Tesseract Extraction Complete!

📊 Summary:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Total lines: {len(lines_dict)}
  Total words: {total_words}
  Language: {language}
  PSM mode: {psm_mode}

📝 Line-by-Line:
"""

        for line_num in sorted(lines_dict.keys()):
            words = lines_dict[line_num]
            line_text = ' '.join([w['text'] for w in words[:8]])
            if len(words) > 8:
                line_text += '...'

            avg_conf = int(np.mean([w['confidence'] for w in words if w['confidence'] > 0]))

            stats += f"""
Line {line_num}: {len(words)} words
  Text: {line_text}
  Confidence: {avg_conf}%
"""

        stats += f"""
✨ Output:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  {total_words} word images
  metadata.json
  lines_summary.json
  annotated.jpg
  preprocessed.jpg

📦 Download ZIP below!
"""

        return annotated, gray_rgb, stats, zip_path

    except Exception as e:
        import traceback
        err = f"❌ Error:\n{str(e)}\n\n{traceback.format_exc()}"
        print(err)
        return None, None, err, None

# Gradio UI
with gr.Blocks(title="Simple Tesseract Word Extraction") as demo:
    gr.Markdown("# 📜 Simple Tesseract Word Extraction")
    gr.Markdown("**Let Tesseract do ALL the work** - no custom segmentation")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="📤 Upload Manuscript")

            with gr.Row():
                lang_select = gr.Dropdown(
                    choices=['kan', 'tam', 'tel', 'mal', 'hin', 'san', 'eng'],
                    value='kan',
                    label="Language"
                )

                psm_select = gr.Dropdown(
                    choices=[
                        ('3 - Auto (default)', '3'),
                        ('4 - Single column', '4'),
                        ('6 - Uniform block', '6'),
                        ('11 - Sparse text', '11')
                    ],
                    value='3',
                    label="Page Segmentation Mode"
                )

            submit_btn = gr.Button("🔍 Extract Words", variant="primary", size="lg")

        with gr.Column():
            out_annotated = gr.Image(type="numpy", label="🎯 Detected Words")
            out_gray = gr.Image(type="numpy", label="📄 Preprocessed")

    out_stats = gr.Textbox(label="📊 Results", lines=30)
    out_zip = gr.File(label="📦 Download ZIP")

    gr.Markdown("""
    ### ✨ How it works:
    1. **Tesseract detects everything** - lines, words, characters
    2. **No custom algorithms** - uses Tesseract's built-in segmentation
    3. **Extract word images** - based on Tesseract's bounding boxes
    4. **Save with metadata** - includes recognized text

    ### 🎯 PSM Modes:
    - **PSM 3** (Auto): Best for most documents
    - **PSM 4** (Column): For single column manuscripts
    - **PSM 6** (Block): For uniform text blocks
    - **PSM 11** (Sparse): For finding scattered text

    ### 📁 Output:
    ```
    kannada_words/
    ├── line00_word001.png
    ├── line00_word002.png
    ├── line01_word001.png
    ├── metadata.json
    └── lines_summary.json
    ```
    """)

    submit_btn.click(
        fn=process_manuscript,
        inputs=[image_input, lang_select, psm_select],
        outputs=[out_annotated, out_gray, out_stats, out_zip]
    )

demo.launch(share=True)
