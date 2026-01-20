"""
Kannada OCR - Enhanced with Accuracy/Loss Tracking
Features: Dual backbones, Advanced preprocessing, Metrics tracking, Screenshot paste support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from transformers import SwinModel
from flask import Flask, request, jsonify, send_from_directory
import numpy as np
from PIL import Image
import io
import base64
import os
import pickle
import signal
import sys
import atexit
import json
from datetime import datetime
from collections import deque
import cv2

app = Flask(__name__)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Global variables
model = None
char_map = {}
reverse_char_map = {}
char_variants = {}
canonical_map = {}
next_idx = 0
training_history = []
optimizer = None
unsaved_changes = False
current_backbone = 'resnet'

# NEW: Metrics tracking
loss_history = deque(maxlen=50)           # Last 50 avg training losses
prediction_results = deque(maxlen=100)    # Last 100 predictions for accuracy

# Paths
SAVE_DIR = 'saved_model'
IMAGES_DIR = os.path.join(SAVE_DIR, 'training_images')
MODEL_PATH_RESNET = os.path.join(SAVE_DIR, 'kannada_resnet_transformer.pt')
MODEL_PATH_SWIN = os.path.join(SAVE_DIR, 'kannada_swin_transformer.pt')
METADATA_PATH = os.path.join(SAVE_DIR, 'metadata.pkl')
HISTORY_PATH = os.path.join(SAVE_DIR, 'history.pkl')
METRICS_PATH = os.path.join(SAVE_DIR, 'metrics.pkl')
JSON_LOG_PATH = os.path.join(SAVE_DIR, 'training_log.json')
SUMMARY_PATH = os.path.join(SAVE_DIR, 'training_summary.json')


# =====================================================
# Utils
# =====================================================
def ensure_dirs():
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)


def save_training_image(image_data, char, sample_id):
    try:
        char_dir = os.path.join(IMAGES_DIR, char)
        os.makedirs(char_dir, exist_ok=True)
        image_data_clean = image_data.split(',')[1] if ',' in image_data else image_data
        image_bytes = base64.b64decode(image_data_clean)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_path = os.path.join(char_dir, f'{sample_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
        image.save(image_path)
        return image_path
    except Exception as e:
        print(f"Error saving image: {e}")
        return None


def update_json_log(entry):
    try:
        if os.path.exists(JSON_LOG_PATH):
            with open(JSON_LOG_PATH, 'r', encoding='utf-8') as f:
                log_data = json.load(f)
        else:
            log_data = []
        log_data.append(entry)
        with open(JSON_LOG_PATH, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"Error updating JSON log: {e}")
        return False


def calculate_accuracy():
    """Calculate accuracy from recent prediction results"""
    if not prediction_results:
        return 0.0
    correct = sum(1 for r in prediction_results if r.get('correct', False))
    return (correct / len(prediction_results)) * 100.0


def canonical_of(ch: str) -> str:
    """Map variant char -> canonical char (if exists)"""
    return canonical_map.get(ch, ch)


def update_training_summary():
    try:
        char_counts = {}
        for entry in training_history:
            char = entry.get('canonical', entry.get('char'))
            char_counts[char] = char_counts.get(char, 0) + 1

        accuracy = calculate_accuracy()
        avg_loss = float(np.mean(list(loss_history))) if loss_history else 0.0

        summary = {
            'last_updated': datetime.now().isoformat(),
            'total_characters': len(char_map),
            'total_samples': len(training_history),
            'vocab_size': model.decoder_cls.out_features if model else 0,
            'backbone_type': current_backbone,
            'current_accuracy': accuracy,
            'average_loss': avg_loss,
            'character_counts': char_counts,
            'character_list': list(char_map.keys())
        }

        with open(SUMMARY_PATH, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"Error updating summary: {e}")
        return False


# =====================================================
# Advanced Preprocessing
# =====================================================
def preprocess_bbox_region(image, upscale_factor=4):
    """6-STEP PIPELINE for manuscript letters"""
    if isinstance(image, Image.Image):
        image = np.array(image)

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    # Step 1: UPSCALE FIRST
    high_res = cv2.resize(gray, (0, 0), fx=upscale_factor, fy=upscale_factor,
                          interpolation=cv2.INTER_LANCZOS4)

    # Step 2: Denoise
    denoised = cv2.fastNlMeansDenoising(high_res, None, h=10,
                                        templateWindowSize=7, searchWindowSize=21)

    # Step 3: Local contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Step 4: Edge-preserving smoothing
    bilateral = cv2.bilateralFilter(enhanced, d=9, sigmaColor=75, sigmaSpace=75)

    # Step 5: Otsu binarization
    _, binary = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Step 6: Light morphological cleanup
    kernel = np.ones((2, 2), np.uint8)
    final = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # Invert back to black on white
    final = cv2.bitwise_not(final)

    if len(final.shape) == 2:
        final = cv2.cvtColor(final, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(final)


def preprocess_image_advanced(image_data, method='manuscript_best'):
    """Legacy preprocessing methods + NEW advanced pipeline"""
    image_data_clean = image_data.split(',')[1] if ',' in image_data else image_data
    image_bytes = base64.b64decode(image_data_clean)
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img_array = np.array(image)

    # NEW: Advanced upscaling methods
    if method in ['snip_upscale_4x', 'snip_upscale_6x', 'snip_upscale_8x']:
        upscale = int(method.split('_')[-1].replace('x', ''))
        return preprocess_bbox_region(img_array, upscale_factor=upscale)

    # Legacy methods
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    if method == 'manuscript_best':
        denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast_enhanced = clahe.apply(denoised)
        binary = cv2.adaptiveThreshold(contrast_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 15, 10)
        kernel = np.ones((2, 2), np.uint8)
        processed = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    elif method == 'manuscript_enhanced':
        denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        contrast_enhanced = clahe.apply(denoised)
        binary = cv2.adaptiveThreshold(contrast_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 21, 12)
        kernel = np.ones((3, 3), np.uint8)
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        kernel = np.ones((2, 2), np.uint8)
        processed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    else:
        processed = gray

    if len(processed.shape) == 2:
        processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)

    return Image.fromarray(processed)


# =====================================================
# Model Architectures
# =====================================================
class TransformerLayer(nn.Module):
    def __init__(self, d_model=512, nhead=8, dim_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x2 = self.norm1(x)
        x2, _ = self.self_attn(x2, x2, x2)
        x = x + self.dropout1(x2)
        x2 = self.norm2(x)
        x2 = self.linear2(self.dropout(F.gelu(self.linear1(x2))))
        x = x + self.dropout2(x2)
        return x


class KannadaOCR_ResNet(nn.Module):
    def __init__(self, vocab_size=333, n_transformer_layers=3):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        self.resnet50 = nn.Sequential(*list(resnet.children())[:-1])

        for param in self.resnet50.parameters():
            param.requires_grad = False

        resnet_dim = 2048
        transformer_dim = 512

        self.input_projection = nn.Linear(resnet_dim, transformer_dim)
        self.transformer_layers = nn.ModuleList([
            TransformerLayer(d_model=transformer_dim, nhead=8, dim_ff=2048, dropout=0.1)
            for _ in range(n_transformer_layers)
        ])

        self.fc_layers = nn.Sequential(
            nn.Linear(transformer_dim, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        self.decoder_cls = nn.Linear(512, vocab_size)

    def forward(self, x):
        batch_size = x.shape[0]
        with torch.no_grad():
            features = self.resnet50(x)
            features = features.view(batch_size, -1)

        x = self.input_projection(features)
        x = x.unsqueeze(1)

        for transformer in self.transformer_layers:
            x = transformer(x)

        x = x.squeeze(1)
        x = self.fc_layers(x)
        logits = self.decoder_cls(x)
        return logits

    def expand_vocab(self, new_vocab_size):
        old_vocab_size = self.decoder_cls.out_features
        if new_vocab_size <= old_vocab_size:
            return

        print(f"📈 Expanding ResNet vocab: {old_vocab_size} → {new_vocab_size}")
        old_decoder = self.decoder_cls
        new_decoder = nn.Linear(512, new_vocab_size).to(device)

        with torch.no_grad():
            new_decoder.weight[:old_vocab_size] = old_decoder.weight
            new_decoder.bias[:old_vocab_size] = old_decoder.bias

        self.decoder_cls = new_decoder


class KannadaOCR_Swin(nn.Module):
    def __init__(self, vocab_size=333, n_transformer_layers=3):
        super().__init__()
        self.swin = SwinModel.from_pretrained("microsoft/swin-tiny-patch4-window7-224")

        for param in self.swin.parameters():
            param.requires_grad = False

        swin_dim = self.swin.config.hidden_size
        transformer_dim = 512

        self.input_projection = nn.Linear(swin_dim, transformer_dim)
        self.transformer_layers = nn.ModuleList([
            TransformerLayer(d_model=transformer_dim, nhead=8, dim_ff=2048, dropout=0.1)
            for _ in range(n_transformer_layers)
        ])

        self.fc_layers = nn.Sequential(
            nn.Linear(transformer_dim, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        self.decoder_cls = nn.Linear(512, vocab_size)

    def forward(self, x):
        with torch.no_grad():
            outputs = self.swin(x)
            tokens = outputs.last_hidden_state

        x = self.input_projection(tokens)

        for transformer in self.transformer_layers:
            x = transformer(x)

        x = x.mean(dim=1)
        x = self.fc_layers(x)
        logits = self.decoder_cls(x)
        return logits

    def expand_vocab(self, new_vocab_size):
        old_vocab_size = self.decoder_cls.out_features
        if new_vocab_size <= old_vocab_size:
            return

        print(f"📈 Expanding Swin vocab: {old_vocab_size} → {new_vocab_size}")
        old_decoder = self.decoder_cls
        new_decoder = nn.Linear(512, new_vocab_size).to(device)

        with torch.no_grad():
            new_decoder.weight[:old_vocab_size] = old_decoder.weight
            new_decoder.bias[:old_vocab_size] = old_decoder.bias

        self.decoder_cls = new_decoder


def create_model(vocab_size=333, backbone='resnet'):
    if backbone == 'swin':
        m = KannadaOCR_Swin(vocab_size=vocab_size, n_transformer_layers=3)
    else:
        m = KannadaOCR_ResNet(vocab_size=vocab_size, n_transformer_layers=3)
    return m.to(device)


# =====================================================
# Checkpoint
# =====================================================
def save_checkpoint():
    global model, optimizer, char_map, reverse_char_map, next_idx, training_history
    global char_variants, canonical_map, unsaved_changes, current_backbone
    global loss_history, prediction_results

    try:
        ensure_dirs()
        print("💾 Saving checkpoint...")

        model_path = MODEL_PATH_SWIN if current_backbone == 'swin' else MODEL_PATH_RESNET

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
            'vocab_size': model.decoder_cls.out_features,
            'backbone': current_backbone
        }, model_path)

        with open(METADATA_PATH, 'wb') as f:
            pickle.dump({
                'char_map': char_map,
                'reverse_char_map': reverse_char_map,
                'char_variants': char_variants,
                'canonical_map': canonical_map,
                'next_idx': next_idx,
                'backbone': current_backbone
            }, f)

        with open(HISTORY_PATH, 'wb') as f:
            pickle.dump(training_history, f)

        with open(METRICS_PATH, 'wb') as f:
            pickle.dump({
                'loss_history': list(loss_history),
                'prediction_results': list(prediction_results)
            }, f)

        update_training_summary()
        unsaved_changes = False

        print(f"✅ Saved: {len(char_map)} chars, {len(training_history)} samples")
        return True

    except Exception as e:
        print(f"❌ Save failed: {e}")
        return False


def load_checkpoint(backbone='resnet'):
    global model, optimizer, char_map, reverse_char_map, next_idx, training_history
    global char_variants, canonical_map, unsaved_changes, current_backbone
    global loss_history, prediction_results

    try:
        model_path = MODEL_PATH_SWIN if backbone == 'swin' else MODEL_PATH_RESNET

        if os.path.exists(model_path) and os.path.exists(METADATA_PATH):
            print(f"📂 Loading {backbone.upper()} checkpoint...")

            with open(METADATA_PATH, 'rb') as f:
                meta = pickle.load(f)

            char_map = meta['char_map']
            reverse_char_map = meta['reverse_char_map']
            char_variants = meta.get('char_variants', {})
            canonical_map = meta.get('canonical_map', {})
            next_idx = meta['next_idx']
            stored_backbone = meta.get('backbone', backbone)

            # Backbone mismatch safety
            if stored_backbone != backbone:
                print(f"⚠️ Metadata shows {stored_backbone}, requested {backbone}")
                current_backbone = backbone
                model = create_model(vocab_size=max(333, next_idx), backbone=backbone)
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=0.001, weight_decay=0.01
                )
                return False

            checkpoint = torch.load(model_path, map_location=device)
            vocab_size = checkpoint.get('vocab_size', max(333, next_idx))
            checkpoint_backbone = checkpoint.get('backbone', backbone)

            if checkpoint_backbone != backbone:
                print(f"⚠️ Checkpoint mismatch: {checkpoint_backbone} vs {backbone}")
                current_backbone = backbone
                model = create_model(vocab_size=vocab_size, backbone=backbone)
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=0.001, weight_decay=0.01
                )
                return False

            current_backbone = backbone
            model = create_model(vocab_size, backbone=backbone)

            try:
                model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            except Exception as load_err:
                print(f"❌ Load failed: {load_err}")
                model = create_model(vocab_size, backbone=backbone)

            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=0.001, weight_decay=0.01
            )

            if checkpoint.get('optimizer_state_dict'):
                try:
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                except:
                    print("⚠️ Optimizer mismatch → fresh optimizer")

            if os.path.exists(HISTORY_PATH):
                with open(HISTORY_PATH, 'rb') as f:
                    training_history = pickle.load(f)

            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH, 'rb') as f:
                    metrics = pickle.load(f)
                    loss_history = deque(metrics.get('loss_history', []), maxlen=50)
                    prediction_results = deque(metrics.get('prediction_results', []), maxlen=100)

            unsaved_changes = False
            print(f"✅ Loaded: {len(char_map)} chars, {len(training_history)} samples")
            return True

        else:
            print(f"📄 No checkpoint, creating new {backbone} model")
            current_backbone = backbone
            model = create_model(vocab_size=max(333, next_idx), backbone=backbone)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=0.001, weight_decay=0.01
            )
            return False

    except Exception as e:
        print(f"❌ Load failed: {e}")
        import traceback
        traceback.print_exc()
        current_backbone = backbone
        model = create_model(vocab_size=max(333, next_idx), backbone=backbone)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=0.001, weight_decay=0.01
        )
        return False


# =====================================================
# Image preprocessing -> tensor
# =====================================================
preprocess_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


def preprocess_image(image_data, method='manuscript_best'):
    processed_img = preprocess_image_advanced(image_data, method)
    tensor = preprocess_transform(processed_img).unsqueeze(0)
    return tensor.to(device)


def update_char_map(char):
    global char_map, reverse_char_map, next_idx, model, unsaved_changes

    if char not in char_map:
        char_map[char] = next_idx
        reverse_char_map[next_idx] = char
        next_idx += 1
        unsaved_changes = True

        current_vocab_size = model.decoder_cls.out_features
        if next_idx > current_vocab_size:
            new_vocab_size = max(current_vocab_size + 50, next_idx + 10)
            model.expand_vocab(new_vocab_size)

    return char_map[char]


def link_variants(char1, char2):
    global char_variants, canonical_map, unsaved_changes

    if char1 in canonical_map:
        canonical = canonical_map[char1]
    elif char2 in canonical_map:
        canonical = canonical_map[char2]
    else:
        canonical = char1

    canonical_map[char1] = canonical
    canonical_map[char2] = canonical

    if canonical not in char_variants:
        char_variants[canonical] = set()

    char_variants[canonical].add(char1)
    char_variants[canonical].add(char2)

    unsaved_changes = True
    return canonical


# =====================================================
# Flask Routes
# =====================================================
@app.route('/')
def index():
    # ✅ FIX: use correct filename (case-sensitive on Linux)
    return send_from_directory('.', 'result.html')


@app.route('/switch_backbone', methods=['POST'])
def switch_backbone():
    global model, optimizer, current_backbone, unsaved_changes

    try:
        data = request.get_json(force=True)
        new_backbone = data.get('backbone', 'resnet')

        if new_backbone not in ['resnet', 'swin']:
            return jsonify({'success': False, 'error': 'Invalid backbone'}), 400

        if new_backbone == current_backbone:
            return jsonify({
                'success': True,
                'backbone': current_backbone,
                'message': f'{new_backbone.upper()} already active'
            })

        # Save current before switching
        if unsaved_changes:
            print(f"💾 Saving {current_backbone} before switch")
            save_checkpoint()

        print(f"🔄 Switching: {current_backbone} → {new_backbone}")
        loaded = load_checkpoint(backbone=new_backbone)

        return jsonify({
            'success': True,
            'backbone': current_backbone,
            'loaded_existing': loaded,
            'chars_learned': len(char_map),
            'total_samples': len(training_history),
            'vocab_size': model.decoder_cls.out_features,
            'accuracy': calculate_accuracy(),
            'avg_loss': float(np.mean(list(loss_history))) if loss_history else 0.0
        })

    except Exception as e:
        print(f"Switch error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/train', methods=['POST'])
def train():
    global model, optimizer, training_history, unsaved_changes, loss_history

    try:
        data = request.json
        image_data = data.get('image')
        char = data.get('char')
        variant_of = data.get('variant_of')
        preprocess_method = data.get('preprocess_method', 'manuscript_best')

        # ✅ NEW: epochs from frontend (1..50)
        epochs = int(data.get('epochs', 5))
        epochs = max(1, min(epochs, 50))

        if not image_data or not char:
            return jsonify({'success': False, 'error': 'Missing data'}), 400

        char = char.strip()

        # ✅ FIX: allow combos (longer than 3)
        if len(char) > 10:
            return jsonify({'success': False, 'error': 'Char too long'}), 400

        sample_id = len(training_history) + 1
        image_path = save_training_image(image_data, char, sample_id)
        img_tensor = preprocess_image(image_data, method=preprocess_method)

        # Handle variants and canonical forms
        if variant_of:
            canonical = link_variants(char, variant_of)
            char_idx = update_char_map(canonical)
            training_char = canonical
        else:
            if char in canonical_map:
                canonical = canonical_map[char]
                char_idx = update_char_map(canonical)
                training_char = canonical
            else:
                char_idx = update_char_map(char)
                training_char = char

        target = torch.tensor([char_idx], dtype=torch.long).to(device)

        model.train()
        losses = []

        for _ in range(epochs):
            optimizer.zero_grad()
            logits = model(img_tensor)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        avg_loss = float(np.mean(losses))
        loss_history.append(avg_loss)

        history_entry = {
            'sample_id': sample_id,
            'char': char,
            'canonical': training_char,
            'loss': avg_loss,
            'char_idx': char_idx,
            'timestamp': datetime.now().isoformat(),
            'image_path': image_path,
            'is_variant': variant_of is not None,
            'variant_of': variant_of,
            'preprocess_method': preprocess_method,
            'backbone': current_backbone,
            'epochs': epochs
        }
        training_history.append(history_entry)

        json_entry = {
            'sample_id': sample_id,
            'timestamp': history_entry['timestamp'],
            'character': char,
            'canonical_form': training_char,
            'character_index': char_idx,
            'loss': avg_loss,
            'epochs': epochs,
            'backbone': current_backbone,
            'total_chars': len(char_map),
            'vocab_size': model.decoder_cls.out_features
        }
        update_json_log(json_entry)

        unsaved_changes = True
        saved = False
        if len(training_history) % 10 == 0:
            saved = save_checkpoint()

        return jsonify({
            'success': True,
            'sample_id': sample_id,
            'loss': avg_loss,
            'epochs_used': epochs,
            'all_losses': list(loss_history)[-20:],
            'chars_learned': len(char_map),
            'total_samples': len(training_history),
            'saved': saved,
            'trained_as': training_char,
            'backbone': current_backbone,
            'vocab_size': model.decoder_cls.out_features,
            'accuracy': calculate_accuracy()
        })

    except Exception as e:
        print(f"Train error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/predict', methods=['POST'])
def predict():
    global model, prediction_results

    try:
        data = request.json
        image_data = data.get('image')
        preprocess_method = data.get('preprocess_method', 'manuscript_best')
        expected_char = data.get('expected_char', None)

        if not image_data:
            return jsonify({'success': False, 'error': 'No image'}), 400

        img_tensor = preprocess_image(image_data, method=preprocess_method)

        model.eval()
        with torch.no_grad():
            logits = model(img_tensor)
            probs = F.softmax(logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, pred_idx].item()   # ✅ 0..1

        pred_char = reverse_char_map.get(pred_idx, '?')

        # Accuracy logging only when expected provided
        if expected_char:
            is_correct = canonical_of(pred_char) == canonical_of(expected_char)
            prediction_results.append({
                'correct': is_correct,
                'predicted': pred_char,
                'expected': expected_char,
                'confidence': float(confidence) * 100.0,
                'timestamp': datetime.now().isoformat()
            })

        # ✅ FIX: top_k based on vocab size
        top_k = min(3, probs.shape[-1])
        top_probs, top_indices = torch.topk(probs[0], top_k)

        top_3 = []
        for idx, prob in zip(top_indices.tolist(), top_probs.tolist()):
            if idx in reverse_char_map:
                top_3.append({'char': reverse_char_map[idx], 'confidence': prob * 100.0})

        return jsonify({
            'success': True,

            # ✅ Frontend required
            'prediction': pred_char,
            'confidence': float(confidence),   # ✅ FIXED (0..1)

            # extra
            'top_3': top_3,
            'backbone': current_backbone
        })

    except Exception as e:
        print(f"Predict error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def stats():
    accuracy = calculate_accuracy()
    avg_loss = float(np.mean(list(loss_history))) if loss_history else 0.0

    return jsonify({
        'chars_learned': len(char_map),
        'total_samples': len(training_history),
        'vocab_size': model.decoder_cls.out_features if model else 0,
        'backbone': current_backbone,
        'unsaved_changes': unsaved_changes,
        'accuracy': accuracy,
        'avg_loss': avg_loss,
        'loss_history': list(loss_history)[-20:]
    })


@app.route('/history', methods=['GET'])
def get_history():
    try:
        return jsonify({
            "history": training_history[-300:],
            "total": len(training_history)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/save', methods=['POST'])
def manual_save():
    try:
        saved = save_checkpoint()
        return jsonify({'success': saved})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# =====================================================
# Shutdown handlers
# =====================================================
def cleanup_on_exit():
    global unsaved_changes
    if unsaved_changes:
        print("\n💾 Saving before exit...")
        save_checkpoint()


def signal_handler(sig, frame):
    print("\n🛑 Shutdown signal received")
    cleanup_on_exit()
    sys.exit(0)


atexit.register(cleanup_on_exit)
signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


# =====================================================
# Main
# =====================================================
if __name__ == '__main__':
    print("=" * 70)
    print("🧠 KANNADA OCR - ENHANCED WITH METRICS TRACKING")
    print("=" * 70)
    print(f"Device: {device}")
    print("Backbones: ResNet50 | Swin Transformer")
    print("Input: Canvas Drawing + Image Upload + Screenshot Paste")
    print("Preprocessing: 6-Step Advanced Pipeline Available")
    print("Metrics: Accuracy & Loss Tracking")
    print("=" * 70)

    ensure_dirs()
    load_checkpoint(backbone='resnet')

    print("\n🚀 Starting Flask server...")
    print("📡 Server running at: http://127.0.0.1:5000")
    print("📡 Access from network: http://0.0.0.0:5000")
    print("=" * 70)

    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
