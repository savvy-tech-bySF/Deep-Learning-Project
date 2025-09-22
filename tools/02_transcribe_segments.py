# tools/02_transcribe_segments_progress.py
import os, sys, json, time, subprocess, tempfile
from pathlib import Path
from typing import List, Dict, Any

# ---- Runtime safety (Windows OpenMP & threads) ----
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# ---------- CONFIG ----------
LANG = "ur"          # Urdu
MODEL = "large-v2"   # "large-v3" if cached
BEAM_SIZE = 5
BEST_OF = 5
MIN_SEG = 0.6
MAX_SEG = 15.0
CHECKPOINT_EVERY = 5   # write partial file every N segments
VERBOSE_EVERY = 5      # print detail every N segments
# ----------------------------

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

def _print(*a, **k):
    # light timestamped print
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}]", *a, **k)

def cut_wav(src_video: Path, start: float, end: float, dst_wav: Path):
    dur = max(0.0, end - start)
    if dur <= 0:
        raise ValueError("non-positive duration")
    subprocess.run(
        [FFMPEG, "-y", "-ss", f"{start:.3f}", "-i", str(src_video),
         "-t", f"{dur:.3f}", "-ac", "1", "-ar", "16000", "-vn", str(dst_wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

def transcribe_chunk_fw(wav_path: Path, model):
    from faster_whisper import WhisperModel  # just to hint types; not used
    segments, _info = model.transcribe(
        str(wav_path),
        language=LANG,
        task="transcribe",
        word_timestamps=True,
        beam_size=BEAM_SIZE,
        best_of=BEST_OF,
        vad_filter=False,                 # VAD already done
        condition_on_previous_text=False,
        temperature=0.0,
        initial_prompt=(
            "یہ آڈیو پاکستانی اردو نیوز اینکرز اور پوڈکاسٹرز کی گفتگو ہے۔ "
            "اس میں اسرائیل، فلسطین، غزہ، اقوام متحدہ، سیزفائر، رفح، مغربی کنارہ، حماس جیسے الفاظ شامل ہو سکتے ہیں۔"
        ),
    )
    all_words: List[Dict[str, Any]] = []
    full_text: List[str] = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if txt:
            full_text.append(txt)
        if getattr(seg, "words", None):
            for w in seg.words:
                all_words.append({
                    "start": float(w.start or 0.0),
                    "end":   float(w.end or 0.0),
                    "word":  (w.word or "").strip()
                })
    return (" ".join(full_text)).strip(), all_words

def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

def main():
    from faster_whisper import WhisperModel
    from tqdm import tqdm

    # ffmpeg check
    try:
        subprocess.run([FFMPEG, "-version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        _print("ERROR: ffmpeg not found. Install it or `pip install imageio-ffmpeg`.")
        sys.exit(1)

    seg_dir = Path("speech_segments")
    js_files = sorted(seg_dir.glob("*.speech.json"))
    if not js_files:
        _print("No *.speech.json found in speech_segments/")
        return

    device = "cuda" if _cuda_available() else "cpu"
    _print(f"Loading faster-whisper model='{MODEL}' on device='{device}' …")
    t0 = time.time()
    model = WhisperModel(MODEL, device=device, compute_type="float32")
    _print(f"Model loaded in {time.time()-t0:.1f}s")

    for js in js_files:
        meta = json.loads(js.read_text(encoding="utf-8"))
        video = Path(meta["video"])
        spans = [(float(s), float(e)) for s, e in meta.get("segments", [])]

        out_final = js.with_suffix(".with_words.json")
        out_partial = js.with_suffix(".with_words.json.partial")

        # resume if partial exists
        enriched: List[Dict[str, Any]] = []
        if out_partial.exists():
            try:
                prev = json.loads(out_partial.read_text(encoding="utf-8"))
                enriched = prev.get("segments_enriched", [])
                _print(f"{js.name}: resuming from partial ({len(enriched)} segments already).")
            except Exception:
                _print(f"{js.name}: partial exists but unreadable; starting fresh.")

        already = len(enriched)
        total = len(spans)
        if total == 0:
            _print(f"{js.name}: 0 segments, skipping.")
            continue

        _print(f"{js.name}: {total} segments (processing {total-already} remaining)…")
        start_time = time.time()
        wrote_since = 0

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pbar = tqdm(total=total-already, unit="seg", desc=f"{js.name}")
            try:
                for idx, (s, e) in enumerate(spans[already:], start=already):
                    seg_dur = e - s
                    # filter short/long
                    if seg_dur < MIN_SEG or seg_dur > MAX_SEG:
                        enriched.append({"start": s, "end": e, "text": "", "words": []})
                    else:
                        wav = td / f"seg_{int(s*1000)}_{int(e*1000)}.wav"
                        st = time.time()
                        try:
                            cut_wav(video, s, e, wav)
                            text, words = transcribe_chunk_fw(wav, model)
                            # shift to absolute time
                            for w in words:
                                w["start"] += s
                                w["end"]   += s
                            enriched.append({"start": s, "end": e, "text": text, "words": words})
                        except Exception as ex:
                            enriched.append({"start": s, "end": e, "text": "", "words": [], "error": str(ex)})
                        took = time.time() - st

                    wrote_since += 1
                    pbar.update(1)

                    # periodic console detail
                    if wrote_since % VERBOSE_EVERY == 0:
                        done = len(enriched)
                        elapsed = time.time() - start_time
                        rate = done / elapsed if elapsed > 0 else 0
                        eta = (total - done) / rate if rate > 0 else float("inf")
                        _print(f"  seg {idx+1}/{total} | last_dur={seg_dur:.2f}s | done={done} | {rate:.2f} seg/s | ETA ~{eta/60:.1f} min")

                    # checkpoint every N segments
                    if wrote_since % CHECKPOINT_EVERY == 0:
                        out = {"video": str(video), "segments_enriched": enriched}
                        out_partial.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

            except KeyboardInterrupt:
                _print("Interrupted! Writing partial file…")
                out = {"video": str(video), "segments_enriched": enriched}
                out_partial.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                raise
            finally:
                pbar.close()

        # final write & promote .partial -> final
        out = {"video": str(video), "segments_enriched": enriched}
        out_partial.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        out_partial.replace(out_final)

        elapsed = time.time() - start_time
        _print(f"✔ {js.name}: wrote {len(enriched)} segments → {out_final.name} in {elapsed/60:.1f} min")

    _print("All files done.")

if __name__ == "__main__":
    main()
