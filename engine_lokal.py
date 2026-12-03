# -*- coding: utf-8 -*-
"""engine_lokal.py — Mesin Generasi Motif Batik Offline berbasis GPU Lokal
Mendukung NVIDIA CUDA, AMD/Intel GPU via DirectML (mis. Radeon RX 6500M 4 GB), serta fallback CPU.
"""

import gc
import io
import json
import os
import struct
import threading
import time
from datetime import datetime
from typing import Callable, Optional

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import SlicedAttnProcessor
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
OUT_DIR = os.path.join(BASE_DIR, "hasil_lokal")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DB_REPO = "madmasyhur/sd-batik-dreambooth"
BASE_REPO = "izzudd/sd-batik-llava"

# ----------------------------------------------------------------------------
# Kamus 44 Kelas Kanonikal & Dynamic Prompt Middleware (sinkron dengan Colab 03)
# ----------------------------------------------------------------------------
DESKRIPSI_VISUAL_44 = {
    "wagastu": "perforated monstera deliciosa leaves and spring butterflies with woven bamboo accents",
    "tiepoek": "split mangosteen fruit cross-sections and clove flower buds with traditional sogan symmetry",
    "azyfa": "marine life squid octopus and seahorse motifs with coastal sea creatures",
    "lembayung": "flying heron crane wings and swirling deep ocean waves",
    "mekar_sari": "folding fan bitter-melon leaves and blooming bright red yellow amaryllis flowers",
    "jayyida": "palmate cassava leaves tape menyok and sapodilla foliage in golden orange and emerald green",
    "organik_buring": "serrated tamarind daun asem leaves and organic botanical foliage vines",
    "kantil": "traditional Panji mask carvings and white magnolia cempaka flower buds",
    "satrio_manah": "coastal percussion drum and sharp diagonal archer arrow stripes",
    "mulifah": "winged ancient temple gate gapura and blooming crimson hibiscus vines",
    "istiqomah": "banana bunch pisang setandon and wavy sea-grape latohan seaweed tendrils",
    "sukun": "broad lobed breadfruit daun sukun leaves in red and golden yellow over blue waves",
    "fatihah_collection": "fluttering jasmine butterflies kupu mlaten and chrysanthemum amethyst blossoms",
    "hamparan_rintik": "white diagonal raindrop streaks and heart-shaped hibiscus daun waru leaves",
    "krajan": "coffee bean clusters and blooming magenta trumpet flowers with golden veins",
    "lana": "wild forest orchid blossoms and botanical leaves outlined with golden wax lines",
    "afiq_jaya": "blooming purple and crimson saraca asoca ashoka flower clusters on clean white cloth",
    "bengkel": "rain-tree trembesi canopy leaves and twilight rose blossoms",
    "baronggung": "ginger rhizome jahewono and coral reef waves with golden dragon tendrils",
    "blimbing": "five-pointed starfruit cross-sections and lotus monument motifs",
    "chotifah": "taro sente leaves and twin milkfish catfish bandeng lele emblems",
    "mutiara_sendang": "water hyacinth eceng gondok floating leaves and rose heron contours",
    "rahayu": "clove butterflies and traditional coastal floral vines with white cecek dots",
    "soendari": "hibiscus and lotus floral vines on crimson background",
    "dayak": "interlocking curvilinear fern shoots and tribal shield scrolls",
    "bali": "symmetrical winged lion crown engraving and ornate floral medallions",
    "gentongan": "bold crimson and yellow coastal flora speckled with fine white cecek dots on deep blue",
    "ceplok": "repeating geometric rosette medallions and eight-pointed star grid lattice",
    "betawi": "pointed triangular bamboo shoot pucuk rebung tumpal rows in bright coastal colors",
    "lasem": "sinuous golden-yellow and turquoise dragon serpents on crimson blood-red background",
    "cendrawasih": "graceful bird of paradise tail feathers and tropical foliage",
    "garutan": "diagonal geometric diamond lereng and peacock feather stripes",
    "jumputan": "tie-dye starburst dot rings and shibori geometric diamonds",
    "kawung": "four-lobed intersecting oval palm fruit geometric symmetry",
    "keraton": "sacred royal garuda wing feathers and palace sogan medallions",
    "megamendung": "layered concentric horizontal cloud curves in blue gradation",
    "nitik": "micro-dotted square woven textile simulation blossoms",
    "parang": "parallel 45-degree diagonal interlocking knife-wave bands",
    "sasirangan": "vertical wavy stitched tie-dye bands and zigzag stripes",
    "sekar": "patchwork island mosaic of diverse botanical ornaments",
    "sidoluhur": "diamond lattice filled with royal throne and butterfly ornaments",
    "sidomukti": "symmetrical diamond trellis containing butterflies and single wing motifs",
    "sogan": "warm earthy terracotta sogan brown and ivory classical floral geometry",
    "tambal": "triangular geometric patchwork fields filled with diverse traditional motifs",
}

KLASIK_TOKENS = {
    "bali": "balbtk", "betawi": "btwbtk", "cendrawasih": "cenbtk", "ceplok": "cplbtk",
    "dayak": "dykbtk", "garutan": "garbtk", "gentongan": "gntbtk", "jumputan": "jumbtk",
    "kawung": "kawbtk", "keraton": "krtbtk", "lasem": "lasbtk", "megamendung": "mgmbtk",
    "nitik": "nitbtk", "parang": "prgbtk", "sasirangan": "sasbtk", "sekar": "sekbtk",
    "sidoluhur": "sidlbtk", "sidomukti": "sidmbtk", "sogan": "sgnbtk", "tambal": "tambtk",
}


def buat_token_ortogonal(nama_galeri: str) -> str:
    g = nama_galeri.lower().strip()
    if g == "baronggung":
        return "brgbtk"
    if g == "satrio_manah":
        return "strmbtk"
    bersih = g.replace("_", "")
    konsonan = [c for c in bersih if c.isalpha() and c not in "aiueo"]
    token = "".join(konsonan[:3]) + "btk"
    return token if len(token) > 3 else bersih[:3] + "btk"


GALERI_24_JATIM = [
    "wagastu", "tiepoek", "azyfa", "lembayung", "mekar_sari", "jayyida",
    "organik_buring", "kantil", "satrio_manah", "mulifah", "istiqomah", "sukun",
    "fatihah_collection", "hamparan_rintik", "krajan", "lana", "afiq_jaya", "bengkel",
    "baronggung", "blimbing", "chotifah", "mutiara_sendang", "rahayu", "soendari",
]
KATALOG_44 = dict(KLASIK_TOKENS)
for g in GALERI_24_JATIM:
    KATALOG_44[g] = buat_token_ortogonal(g)

PEMETAAN_KATA = {}
for k, tok in KATALOG_44.items():
    PEMETAAN_KATA[k.replace("_", " ")] = (k, tok, DESKRIPSI_VISUAL_44.get(k, k))

EXTRA_KEYWORDS = {
    "monstera": "wagastu", "manggis": "tiepoek", "cengkeh": "tiepoek",
    "cumi": "azyfa", "gurita": "azyfa", "kuda laut": "azyfa",
    "bangau": "lembayung", "ombak": "lembayung", "kipas": "mekar_sari",
    "amarilis": "mekar_sari", "singkong": "jayyida", "daun asem": "organik_buring",
    "topeng": "kantil", "cempaka": "kantil", "gendang": "satrio_manah",
    "anak panah": "satrio_manah", "gapura": "mulifah", "kembang sepatu": "mulifah",
    "pisang": "istiqomah", "latohan": "istiqomah", "krisan": "fatihah_collection",
    "rintik": "hamparan_rintik", "daun waru": "hamparan_rintik",
    "biji kopi": "krajan", "terompet": "krajan", "anggrek": "lana",
    "ashoka": "afiq_jaya", "trembesi": "bengkel", "jahe": "baronggung",
    "belimbing": "blimbing", "talas": "chotifah", "eceng gondok": "mutiara_sendang",
    "teratai": "soendari", "lotus": "soendari",
    "pakis": "dayak", "singa": "bali", "cecek": "gentongan", "roset": "ceplok",
    "pucuk rebung": "betawi", "naga": "lasem", "awan": "megamendung",
    "lereng": "parang", "parang": "parang",
}
for kw, cls in EXTRA_KEYWORDS.items():
    PEMETAAN_KATA[kw] = (cls, KATALOG_44[cls], DESKRIPSI_VISUAL_44[cls])

PEMETAAN_WARNA = {
    "merah": "vibrant red", "marun": "deep rich maroon red", "magenta": "vivid magenta pink",
    "hijau": "rich emerald green", "limau": "bright lime green", "zamrud": "deep emerald green",
    "biru": "vivid ocean blue", "toska": "vivid turquoise blue", "ungu": "royal violet purple",
    "pirus": "vivid sky blue", "dongker": "deep ocean blue", "lembayung": "violet twilight purple",
    "kuning": "bright sunny yellow", "emas": "golden yellow accents", "oranye": "vibrant orange red",
    "putih": "clean white accents", "hitam": "deep midnight black background", "sogan": "warm golden sogan brown",
    "cokelat": "warm golden sogan brown", "coklat": "warm golden sogan brown",
}

NEGATIVE_PROMPT_CLEAN = (
    "micro texture, reptile skin, snake skin, cracked stone, cracked wax, "
    "muddy colors, dense noise, chaotic clutter, blurry, low contrast, "
    "mannequin, model, human body, dress, clothes, folded fabric, garment, "
    "realistic photo, 3d, realistic shading, shadows, table, floor, distorted"
)


def dynamic_prompt_middleware(teks_user: str):
    teks = teks_user.lower()
    terdeteksi, seen = [], set()
    for kw, info in PEMETAAN_KATA.items():
        if kw in teks and info[0] not in seen:
            terdeteksi.append(info)
            seen.add(info[0])

    warna = []
    for kw, col_en in PEMETAAN_WARNA.items():
        if kw in teks and col_en not in warna:
            warna.append(col_en)
    if not warna:
        warna = ["vibrant traditional batik palette", "high contrast"]

    if not terdeteksi:
        prompt_en = (
            f"a traditional Indonesian batik pattern featuring {teks_user}, "
            f"{', '.join(warna)}, bold clean outlines, flat 2d textile art, high contrast, seamless motif"
        )
        return prompt_en, [{"kelas": "bebas (umum)", "token": "tanpa-token"}], warna

    if len(terdeteksi) == 1:
        g1, t1, d1 = terdeteksi[0]
        prompt_en = (
            f"a vibrant {t1} {g1} batik pattern, large distinct {d1}, {', '.join(warna)}, "
            f"bold clean outlines, elegant flat 2d textile art, high contrast, seamless surface design"
        )
        sel = [{"kelas": g1, "token": t1}]
    else:
        g1, t1, d1 = terdeteksi[0]
        g2, t2, d2 = terdeteksi[1]
        prompt_en = (
            f"a creative fusion of {t1} {g1} and {t2} {g2} batik pattern, "
            f"combining distinct {d1} with {d2}, {', '.join(warna)}, "
            f"bold clean outlines, elegant flat 2d textile art, high contrast, seamless surface design"
        )
        sel = [{"kelas": g1, "token": t1}, {"kelas": g2, "token": t2}]

    return prompt_en, sel, warna


# ----------------------------------------------------------------------------
# Deteksi GPU Lokal & Loader Streaming Non-Mmap (Hemat RAM / Pagefile Windows)
# ----------------------------------------------------------------------------
def deteksi_akselerator():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16, f"NVIDIA CUDA ({torch.cuda.get_device_name(0).strip()})", "cuda"
    try:
        import torch_directml  # type: ignore
        if torch_directml.is_available():
            cnt = torch_directml.device_count()
            best_idx = 0
            for idx in range(cnt):
                nm = torch_directml.device_name(idx).replace("\x00", "").strip()
                if any(tag in nm.upper() for tag in ("RX ", "RTX", "GTX", "ARC", "VEGA", "RADEON PRO")):
                    best_idx = idx
                    break
            nama = torch_directml.device_name(best_idx).replace("\x00", "").strip()
            return torch_directml.device(best_idx), torch.float16, f"GPU DirectML ({nama})", "directml"
    except Exception:
        pass
    return torch.device("cpu"), torch.float32, "CPU (Lambat — disarankan GPU)", "cpu"


def from_pretrained_offline_first(cls, repo_id: str, **kwargs):
    try:
        return cls.from_pretrained(repo_id, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(repo_id, local_files_only=False, **kwargs)


def list_checkpoints():
    return sorted([f for f in os.listdir(CKPT_DIR) if f.endswith(".pt")])


DEVICE_OBJ, DTYPE_MAIN, DEVICE_LABEL, BACKEND_TYPE = deteksi_akselerator()
INFER_LOCK = threading.Lock()


def _snapshot_offline_first(repo_id: str, allow_patterns: list[str]) -> str:
    try:
        return snapshot_download(repo_id, allow_patterns=allow_patterns, local_files_only=True)
    except Exception:
        return snapshot_download(repo_id, allow_patterns=allow_patterns, local_files_only=False)


def _stream_safetensors_no_mmap(module: torch.nn.Module, st_path: str, target_dtype: torch.dtype):
    """Baca berkas .safetensors per tensor memakai I/O standar (tanpa mmap) agar bebas os error 1455."""
    np_dtypes = {
        "F32": np.float32,
        "F16": np.float16,
        "I64": np.int64,
        "I32": np.int32,
        "U8": np.uint8,
    }
    sd = module.state_dict()
    with open(st_path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for k, meta in header.items():
            if k == "__metadata__" or k not in sd:
                continue
            start, end = meta["data_offsets"]
            f.seek(data_base + start)
            raw = f.read(end - start)
            st_dt = meta["dtype"]
            shape = tuple(meta["shape"])
            if st_dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
                ten = torch.from_numpy(u16).view(torch.bfloat16)
            else:
                arr = np.frombuffer(raw, dtype=np_dtypes[st_dt]).reshape(shape).copy()
                ten = torch.from_numpy(arr)
            if ten.is_floating_point():
                ten = ten.to(dtype=target_dtype)
            sd[k].copy_(ten)


def _load_unet_streaming(repo_id: str, dtype: torch.dtype) -> UNet2DConditionModel:
    unet_dir = _snapshot_offline_first(repo_id, ["unet/*"])
    unet_sub = os.path.join(unet_dir, "unet")
    cfg = UNet2DConditionModel.load_config(unet_sub, local_files_only=True)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        unet = UNet2DConditionModel.from_config(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)

    st_path = os.path.join(unet_sub, "diffusion_pytorch_model.safetensors")
    if os.path.exists(st_path):
        _stream_safetensors_no_mmap(unet, st_path, dtype)
    else:
        return UNet2DConditionModel.from_pretrained(repo_id, subfolder="unet", torch_dtype=dtype, low_cpu_mem_usage=False)
    return unet


def _load_vae_streaming(repo_id: str) -> AutoencoderKL:
    vae_dir = _snapshot_offline_first(repo_id, ["vae/*"])
    vae_sub = os.path.join(vae_dir, "vae")
    cfg = AutoencoderKL.load_config(vae_sub, local_files_only=True)
    vae = AutoencoderKL.from_config(cfg)
    st_path = os.path.join(vae_sub, "diffusion_pytorch_model.safetensors")
    if os.path.exists(st_path):
        _stream_safetensors_no_mmap(vae, st_path, torch.float32)
    else:
        return AutoencoderKL.from_pretrained(repo_id, subfolder="vae", low_cpu_mem_usage=False)
    vae.enable_slicing()
    vae.eval()
    return vae


def _load_clip_no_mmap(repo_id: str) -> tuple[CLIPTextModel, CLIPTokenizer]:
    te_dir = _snapshot_offline_first(repo_id, ["text_encoder/*", "tokenizer/*"])
    te_sub = os.path.join(te_dir, "text_encoder")
    clip_cfg = CLIPTextConfig.from_pretrained(te_sub, local_files_only=True)

    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        te = CLIPTextModel(clip_cfg)
    finally:
        torch.set_default_dtype(prev_dt)

    bin_path = os.path.join(te_sub, "pytorch_model.bin")
    st_path = os.path.join(te_sub, "model.safetensors")
    if os.path.exists(bin_path):
        with open(bin_path, "rb") as f:
            te_sd = torch.load(f, map_location="cpu", weights_only=False)
        dst = te.state_dict()
        for k in list(te_sd.keys()):
            v = te_sd.pop(k)
            if k in dst:
                if v.is_floating_point():
                    v = v.half()
                dst[k].copy_(v)
            del v
        del te_sd
        gc.collect()
    elif os.path.exists(st_path):
        _stream_safetensors_no_mmap(te, st_path, torch.float16)
    else:
        te = CLIPTextModel.from_pretrained(repo_id, subfolder="text_encoder", low_cpu_mem_usage=False)

    te = te.float().eval()
    tok = CLIPTokenizer.from_pretrained(os.path.join(te_dir, "tokenizer"), local_files_only=True)
    return te, tok


def init_engine(initial_ckpt: Optional[str] = None) -> dict:
    available = list_checkpoints()
    if initial_ckpt is None and available:
        initial_ckpt = available[0]

    unet = _load_unet_streaming(DB_REPO, DTYPE_MAIN)
    baseline_attn2 = {k: v.detach().cpu().clone() for k, v in unet.named_parameters() if "attn2" in k}

    loaded_name = "Baseline (DreamBooth murni)"
    if initial_ckpt and initial_ckpt != "__baseline__":
        ckpt_path = os.path.join(CKPT_DIR, initial_ckpt)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")
        with open(ckpt_path, "rb") as f:
            ckpt_raw = torch.load(f, map_location="cpu", weights_only=False)
        w_dict = ckpt_raw.get("weights", ckpt_raw) if isinstance(ckpt_raw, dict) else ckpt_raw
        unet.load_state_dict(w_dict, strict=False)
        loaded_name = initial_ckpt
        del ckpt_raw, w_dict
        gc.collect()

    unet.set_attn_processor(SlicedAttnProcessor(slice_size=1))
    for m in unet.modules():
        if hasattr(m, "set_chunk_feed_forward"):
            m.set_chunk_feed_forward(chunk_size=4, dim=1)
    unet.eval()

    # Pindahkan per blok agar puncak commit memory tetap rendah pada Windows 4 GB DirectML.
    for child in unet.children():
        child.to(DEVICE_OBJ, dtype=DTYPE_MAIN)
        gc.collect()

    text_encoder, tokenizer = _load_clip_no_mmap(DB_REPO)
    vae = _load_vae_streaming(BASE_REPO)
    scheduler = from_pretrained_offline_first(DDIMScheduler, BASE_REPO, subfolder="scheduler")
    gc.collect()

    return {
        "unet": unet,
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
        "vae": vae,
        "scheduler": scheduler,
        "baseline_attn2": baseline_attn2,
        "active_ckpt": loaded_name,
        "device_label": DEVICE_LABEL,
        "backend": BACKEND_TYPE,
    }


def switch_checkpoint_inplace(engine: dict, ckpt_filename: str) -> str:
    """Ganti bobot attn2 langsung di VRAM tanpa memuat ulang U-Net/CLIP/VAE."""
    target_label = "Baseline (DreamBooth murni)" if ckpt_filename == "__baseline__" else ckpt_filename
    if engine.get("active_ckpt") == target_label:
        return target_label

    unet = engine["unet"]
    baseline_attn2 = engine["baseline_attn2"]

    with INFER_LOCK, torch.no_grad():
        params = dict(unet.named_parameters())
        for k, v in baseline_attn2.items():
            if k in params:
                params[k].copy_(v.to(device=DEVICE_OBJ, dtype=DTYPE_MAIN))

        if ckpt_filename != "__baseline__":
            ckpt_path = os.path.join(CKPT_DIR, ckpt_filename)
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")
            with open(ckpt_path, "rb") as f:
                ckpt_raw = torch.load(f, map_location="cpu", weights_only=False)
            w_dict = ckpt_raw.get("weights", ckpt_raw) if isinstance(ckpt_raw, dict) else ckpt_raw
            for k, v in w_dict.items():
                if k in params:
                    params[k].copy_(v.to(device=DEVICE_OBJ, dtype=DTYPE_MAIN))
            del ckpt_raw, w_dict
            gc.collect()

        engine["active_ckpt"] = target_label

    return target_label


def _encode_text_cpu(tokenizer: CLIPTokenizer, text_encoder: CLIPTextModel, text: str) -> torch.Tensor:
    inputs = tokenizer(
        text,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return text_encoder(inputs.input_ids)[0]


def generate_batik(
    engine: dict,
    prompt: str,
    use_middleware: bool = True,
    resolution: int = 384,
    steps: int = 28,
    cfg_scale: float = 8.0,
    seed: int = 42,
    negative_prompt: str = NEGATIVE_PROMPT_CLEAN,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> dict:
    if use_middleware:
        compiled_prompt, motifs, _colors = dynamic_prompt_middleware(prompt)
    else:
        compiled_prompt = prompt.strip()
        motifs = [{"kelas": "prompt-mentah", "token": "direct"}]

    res = int(resolution)
    if res not in (256, 384, 512):
        res = 384

    t0 = time.time()
    unet = engine["unet"]
    tokenizer = engine["tokenizer"]
    text_encoder = engine["text_encoder"]
    vae = engine["vae"]
    scheduler = engine["scheduler"]

    with INFER_LOCK, torch.no_grad():
        cond_emb = _encode_text_cpu(tokenizer, text_encoder, compiled_prompt).to(DEVICE_OBJ, dtype=DTYPE_MAIN)
        uncond_emb = _encode_text_cpu(tokenizer, text_encoder, negative_prompt).to(DEVICE_OBJ, dtype=DTYPE_MAIN)

        gnr = torch.Generator(device="cpu").manual_seed(int(seed))
        latents_cpu = torch.randn((1, 4, res // 8, res // 8), generator=gnr, device="cpu", dtype=torch.float32)
        scheduler.set_timesteps(int(steps))
        latents_cpu = latents_cpu * scheduler.init_noise_sigma

        timesteps = scheduler.timesteps
        total_steps = len(timesteps)
        guidance = float(cfg_scale)

        try:
            for idx, t in enumerate(timesteps):
                latent_scaled = scheduler.scale_model_input(latents_cpu, t).to(DEVICE_OBJ, dtype=DTYPE_MAIN)
                t_dev = t.to(DEVICE_OBJ)
                out_u = unet(latent_scaled, t_dev, encoder_hidden_states=uncond_emb, return_dict=False)[0]
                eps_uncond = out_u.cpu().float()
                del out_u
                out_c = unet(latent_scaled, t_dev, encoder_hidden_states=cond_emb, return_dict=False)[0]
                eps_cond = out_c.cpu().float()
                del out_c, latent_scaled, t_dev

                eps = eps_uncond + guidance * (eps_cond - eps_uncond)
                latents_cpu = scheduler.step(eps, t, latents_cpu, return_dict=False)[0]
                if progress_cb is not None:
                    progress_cb(idx + 1, total_steps, time.time() - t0)
        except RuntimeError as e:
            raise ValueError(
                "VRAM GPU 4 GB tidak mencukupi untuk resolusi ini. "
                "Silakan pilih 384×384 atau 256×256 (512×512 membutuhkan GPU >= 6 GB VRAM)."
            ) from e
        finally:
            del cond_emb, uncond_emb
            gc.collect()

        latents_scaled = latents_cpu / vae.config.scaling_factor
        decoded = vae.decode(latents_scaled, return_dict=False)[0]
        img_arr = ((decoded[0].permute(1, 2, 0).numpy() / 2.0 + 0.5).clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
        img = Image.fromarray(img_arr)

    elapsed = round(time.time() - t0, 2)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"batik_{stamp}_s{seed}_{res}px.png"
    out_path = os.path.join(OUT_DIR, fname)
    img.save(out_path)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    return {
        "status": "ok",
        "png_bytes": png_bytes,
        "saved_file": fname,
        "out_path": out_path,
        "compiled_prompt": compiled_prompt,
        "detected_motifs": motifs,
        "elapsed_sec": elapsed,
        "checkpoint": engine["active_ckpt"],
        "device": engine["device_label"],
    }
