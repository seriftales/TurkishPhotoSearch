import inspect
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "app" / "src" / "main" / "assets"
TEST_RESOURCES_DIR = PROJECT_ROOT / "app" / "src" / "test" / "resources"
TEMP_DIR = PROJECT_ROOT / "tools" / "_tmp_siglip_fp32"

MODEL_ID = "google/siglip-base-patch16-256-multilingual"
MAX_LENGTH = 64
IMAGE_SIZE = 256
EMBED_DIM = 768

GOLDEN_TURKISH_QUERIES = [
    "İstanbul'da güneşli sahilde köpek",
    "istanbul günesli sahil",
    "ğüşiöç ĞÜŞİÖÇ",
    "kırmızı araba, mavi gökyüzü!",
    "çay-kahve (2026) #tatil",
    "İzmir'deki sokak kedileri çok tatlı.",
    "Karadeniz'de yağmurlu bir akşam yürüyüşü",
    "   fazla   boşluklu   sorgu   ",
    "doğum günü pastası ve mumlar",
    "bilgisayar mühendisliği laboratuvarı notları 101",
]


class SiglipTextWrapper(nn.Module):
    def __init__(self, text_model: nn.Module):
        super().__init__()
        self.text_model = text_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.text_model(input_ids=input_ids).pooler_output


class SiglipVisionWrapper(nn.Module):
    def __init__(self, vision_model: nn.Module):
        super().__init__()
        self.vision_model = vision_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values=pixel_values).pooler_output


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def export_onnx_compat(model, args, output_path, input_names, output_names):
    kwargs = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": 14,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(model, args, str(output_path), **kwargs)


def export_tokenizer_and_golden():
    print("\n[1/4] SigLIP SentencePiece sozlugu ve Turkce altin test dosyasi uretiliyor...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)
    sp = tokenizer.sp_model

    vocab_path = ASSETS_DIR / "siglip_vocab.tsv"
    vocab_lines = []
    for i in range(sp.get_piece_size()):
        piece = sp.id_to_piece(i).replace("\t", " ").replace("\n", " ")
        score = sp.get_score(i)
        vocab_lines.append(f"{piece}\t{score:.6f}")

    vocab_path.write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")
    print(f"  -> Kaydedildi: {vocab_path} ({len(vocab_lines)} parca)")

    golden_path = TEST_RESOURCES_DIR / "siglip_tokenizer_golden.tsv"
    golden_lines = []
    for query in GOLDEN_TURKISH_QUERIES:
        encoded = tokenizer(
            query,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
        )
        ids_csv = ",".join(str(x) for x in encoded["input_ids"])
        golden_lines.append(f"{query}\t{ids_csv}")

    golden_path.write_text("\n".join(golden_lines) + "\n", encoding="utf-8")
    print(f"  -> Kaydedildi: {golden_path} ({len(golden_lines)} Turkce sorgu)")
    return tokenizer


def export_config(model, tokenizer):
    print("\n[2/4] SigLIP logit_scale, logit_bias ve tokenizer yapilandirmasi kaydediliyor...")
    config = {
        "model_id": MODEL_ID,
        "embed_dim": EMBED_DIM,
        "image_size": IMAGE_SIZE,
        "max_length": MAX_LENGTH,
        "pad_token_id": int(tokenizer.pad_token_id),
        "eos_token_id": int(tokenizer.eos_token_id),
        "unk_token_id": int(tokenizer.unk_token_id),
        "logit_scale_exp": float(model.logit_scale.exp().item()),
        "logit_bias": float(model.logit_bias.item()),
    }
    config_path = ASSETS_DIR / "siglip_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"  -> Kaydedildi: {config_path}")
    print(f"  -> logit_scale_exp={config['logit_scale_exp']:.4f} | logit_bias={config['logit_bias']:.4f}")
    return config


def export_text_model(model, tokenizer):
    print("\n[3/4] SigLIP Metin Kodlayici (Text Encoder) ONNX + INT8 uretiliyor...")
    wrapper = SiglipTextWrapper(model.text_model).eval()

    sample_query = GOLDEN_TURKISH_QUERIES[0]
    encoded = tokenizer(
        sample_query,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(torch.int64)

    fp32_path = TEMP_DIR / "siglip_text_fp32.onnx"
    int8_path = ASSETS_DIR / "siglip_text_int8.onnx"

    with torch.no_grad():
        ref_vec = wrapper(input_ids).numpy()
        export_onnx_compat(
            wrapper,
            (input_ids,),
            fp32_path,
            input_names=["input_ids"],
            output_names=["text_embedding"],
        )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
    )

    ort_inputs = {"input_ids": input_ids.numpy()}
    fp32_vec = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]
    int8_vec = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]

    sim_fp32 = cosine_sim(ref_vec, fp32_vec)
    sim_int8 = cosine_sim(ref_vec, int8_vec)
    size_mb = int8_path.stat().st_size / (1024 * 1024)

    print(f"  -> Cikti boyutu: {int8_vec.shape} | Dosya: {size_mb:.1f} MB")
    print(f"  -> PyTorch vs FP32 ONNX Benzerligi: {sim_fp32:.6f}")
    print(f"  -> PyTorch vs INT8 ONNX Benzerligi: {sim_int8:.6f}")
    assert int8_vec.shape == (1, EMBED_DIM), f"Beklenmeyen cikti boyutu: {int8_vec.shape}"
    assert sim_fp32 > 0.999, f"FP32 export hatali! Benzerlik={sim_fp32}"
    assert sim_int8 > 0.92, f"INT8 kuantizasyon kaybi cok yuksek! Benzerlik={sim_int8}"


def export_vision_model(model):
    print("\n[4/4] SigLIP Gorsel Kodlayici (Vision Encoder) ONNX + INT8 uretiliyor...")
    wrapper = SiglipVisionWrapper(model.vision_model).eval()

    torch.manual_seed(42)
    dummy_pixels = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)

    fp32_path = TEMP_DIR / "siglip_vision_fp32.onnx"
    int8_path = ASSETS_DIR / "siglip_vision_int8.onnx"

    with torch.no_grad():
        ref_vec = wrapper(dummy_pixels).numpy()
        export_onnx_compat(
            wrapper,
            (dummy_pixels,),
            fp32_path,
            input_names=["pixel_values"],
            output_names=["image_embedding"],
        )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    ort_inputs = {"pixel_values": dummy_pixels.numpy()}
    fp32_vec = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]
    int8_vec = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]

    sim_fp32 = cosine_sim(ref_vec, fp32_vec)
    sim_int8 = cosine_sim(ref_vec, int8_vec)
    size_mb = int8_path.stat().st_size / (1024 * 1024)

    print(f"  -> Cikti boyutu: {int8_vec.shape} | Dosya: {size_mb:.1f} MB")
    print(f"  -> PyTorch vs FP32 ONNX Benzerligi: {sim_fp32:.6f}")
    print(f"  -> PyTorch vs INT8 ONNX Benzerligi: {sim_int8:.6f}")
    assert int8_vec.shape == (1, EMBED_DIM), f"Beklenmeyen cikti boyutu: {int8_vec.shape}"
    assert sim_fp32 > 0.999, f"FP32 export hatali! Benzerlik={sim_fp32}"
    assert sim_int8 > 0.92, f"INT8 kuantizasyon kaybi cok yuksek! Benzerlik={sim_int8}"


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_RESOURCES_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    try:
        tokenizer = export_tokenizer_and_golden()
        print("\nHugging Face'ten SigLIP modeli yukleniyor (ilk seferde ~1.5 GB indirebilir)...")
        model = AutoModel.from_pretrained(MODEL_ID)
        model.eval()

        export_config(model, tokenizer)
        export_text_model(model, tokenizer)
        export_vision_model(model)
    finally:
        for f in TEMP_DIR.glob("*"):
            f.unlink(missing_ok=True)
        if TEMP_DIR.exists():
            TEMP_DIR.rmdir()

    print("\nTAMAMLANDI! SigLIP ONNX modelleri, sozluk ve config hazir.")


if __name__ == "__main__":
    main()