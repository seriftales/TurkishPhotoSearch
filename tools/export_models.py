import inspect
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, CLIPVisionModelWithProjection

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "app" / "src" / "main" / "assets"
TEST_RESOURCES_DIR = PROJECT_ROOT / "app" / "src" / "test" / "resources"
TEMP_DIR = PROJECT_ROOT / "tools" / "_tmp_fp32"

TEXT_MODEL_ID = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
VISION_MODEL_ID = "openai/clip-vit-base-patch32"
MAX_LENGTH = 128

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


class TextEncoderOnnxWrapper(nn.Module):

    def __init__(self, transformer: nn.Module, dense_linear: nn.Module):
        super().__init__()
        self.transformer = transformer
        self.dense_linear = dense_linear

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        return self.dense_linear(mean_pooled)


class VisionEncoderOnnxWrapper(nn.Module):

    def __init__(self, vision_model: nn.Module):
        super().__init__()
        self.vision_model = vision_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values=pixel_values).image_embeds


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


def export_vocab_and_golden_tests():
    print("\n[1/3] Gercek vocab.txt ve Turkce altin test dosyasi uretiliyor...")
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
    vocab = tokenizer.get_vocab()
    max_id = max(vocab.values())
    vocab_lines = [""] * (max_id + 1)
    for token, idx in vocab.items():
        vocab_lines[idx] = token

    vocab_path = ASSETS_DIR / "vocab.txt"
    vocab_path.write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")
    print(f"  -> Kaydedildi: {vocab_path} ({len(vocab_lines)} token)")

    golden_path = TEST_RESOURCES_DIR / "tokenizer_golden.tsv"
    lines = []
    for query in GOLDEN_TURKISH_QUERIES:
        encoded = tokenizer(
            query,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
        )
        ids_csv = ",".join(str(x) for x in encoded["input_ids"])
        mask_csv = ",".join(str(x) for x in encoded["attention_mask"])
        lines.append(f"{query}\t{ids_csv}\t{mask_csv}")

    golden_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  -> Kaydedildi: {golden_path} ({len(lines)} Turkce sorgu)")
    return tokenizer


def export_and_quantize_text_model(tokenizer):
    print("\n[2/3] Turkce Metin Kodlayici (Text Encoder) ONNX + INT8 uretiliyor...")
    st_model = SentenceTransformer(TEXT_MODEL_ID, device="cpu")
    st_model.eval()

    transformer = st_model[0].auto_model
    dense_linear = st_model[2].linear
    wrapper = TextEncoderOnnxWrapper(transformer, dense_linear).eval()

    sample_query = GOLDEN_TURKISH_QUERIES[0]
    encoded = tokenizer(
        sample_query,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(torch.int64)
    attention_mask = encoded["attention_mask"].to(torch.int64)

    fp32_path = TEMP_DIR / "text_fp32.onnx"
    int8_path = ASSETS_DIR / "text_int8.onnx"

    with torch.no_grad():
        ref_vec = st_model.encode(sample_query, convert_to_numpy=True)
        export_onnx_compat(
            wrapper,
            (input_ids, attention_mask),
            fp32_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["text_embedding"],
        )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm","Gather"],
    )

    ort_inputs = {
        "input_ids": input_ids.numpy(),
        "attention_mask": attention_mask.numpy(),
    }
    fp32_vec = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]
    int8_vec = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]

    sim_fp32 = cosine_sim(ref_vec, fp32_vec)
    sim_int8 = cosine_sim(ref_vec, int8_vec)
    size_mb = int8_path.stat().st_size / (1024 * 1024)

    print(f"  -> Cikti boyutu: {int8_vec.shape} | Dosya: {size_mb:.1f} MB")
    print(f"  -> PyTorch vs FP32 ONNX Kosinus Benzerligi: {sim_fp32:.6f}")
    print(f"  -> PyTorch vs INT8 ONNX Kosinus Benzerligi: {sim_int8:.6f}")
    assert int8_vec.shape == (1, 512), f"Beklenmeyen cikti boyutu: {int8_vec.shape}"
    assert sim_fp32 > 0.999, f"FP32 export hatali! Benzerlik={sim_fp32}"
    assert sim_int8 > 0.95, f"INT8 kuantizasyon kaybi cok yuksek! Benzerlik={sim_int8}"


def export_and_quantize_vision_model():
    print("\n[3/3] CLIP Gorsel Kodlayici (Vision Encoder) ONNX + INT8 uretiliyor...")
    vision_model = CLIPVisionModelWithProjection.from_pretrained(VISION_MODEL_ID)
    vision_model.eval()
    wrapper = VisionEncoderOnnxWrapper(vision_model).eval()

    torch.manual_seed(42)
    dummy_pixels = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    fp32_path = TEMP_DIR / "vision_fp32.onnx"
    int8_path = ASSETS_DIR / "vision_int8.onnx"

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
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    ort_inputs = {"pixel_values": dummy_pixels.numpy()}
    fp32_vec = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]
    int8_vec = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"]).run(None, ort_inputs)[0]

    sim_fp32 = cosine_sim(ref_vec, fp32_vec)
    sim_int8 = cosine_sim(ref_vec, int8_vec)
    size_mb = int8_path.stat().st_size / (1024 * 1024)

    print(f"  -> Cikti boyutu: {int8_vec.shape} | Dosya: {size_mb:.1f} MB")
    print(f"  -> PyTorch vs FP32 ONNX Kosinus Benzerligi: {sim_fp32:.6f}")
    print(f"  -> PyTorch vs INT8 ONNX Kosinus Benzerligi: {sim_int8:.6f}")
    assert int8_vec.shape == (1, 512), f"Beklenmeyen cikti boyutu: {int8_vec.shape}"
    assert sim_fp32 > 0.999, f"FP32 export hatali! Benzerlik={sim_fp32}"
    assert sim_int8 > 0.95, f"INT8 kuantizasyon kaybi cok yuksek! Benzerlik={sim_int8}"


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_RESOURCES_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    try:
        tokenizer = export_vocab_and_golden_tests()
        export_and_quantize_text_model(tokenizer)
        export_and_quantize_vision_model()
    finally:
        for f in TEMP_DIR.glob("*"):
            f.unlink(missing_ok=True)
        if TEMP_DIR.exists():
            TEMP_DIR.rmdir()

    print("\nTAMAMLANDI! Tum ONNX modelleri ve vocab.txt hazir.")


if __name__ == "__main__":
    main()