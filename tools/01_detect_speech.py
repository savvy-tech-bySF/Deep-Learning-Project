# tools/01_detect_speech.py
import json, subprocess
from pathlib import Path
from loguru import logger

# Robust ffmpeg/ffprobe resolution
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    FFPROBE = imageio_ffmpeg.get_ffprobe_exe()
except Exception:
    FFMPEG = "ffmpeg"
    FFPROBE = "ffprobe"

DATA = Path(".").resolve()
RAW = DATA / "raw_videos"
SEG = DATA / "speech_segments"
SEG.mkdir(parents=True, exist_ok=True)

def to_wav16k(src: Path, dst: Path):
    if dst.exists():
        return
    subprocess.run(
        [FFMPEG, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-vn", str(dst)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

def run_pyannote_vad(wav_path: Path):
    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained("pyannote/voice-activity-detection")
    vad = pipeline(str(wav_path))
    return [(turn.start, turn.end) for turn in vad.get_timeline()]

def run_silero_vad(wav_path: Path):
    import torch
    import torchaudio
    # ensure 16k mono
    wav, sr = torchaudio.load(str(wav_path))
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
        sr = 16000
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad', trust_repo=True)
    (get_speech_timestamps, _, _, _, _) = utils
    # Silero expects 1D tensor
    x = wav[0].cpu()
    ts = get_speech_timestamps(x, model, sampling_rate=sr)
    return [(t['start']/sr, t['end']/sr) for t in ts]

def merge_minmax(segments, min_len=0.6, max_len=12.0, pad=0.05):
    merged = []
    for s, e in segments:
        s = max(0.0, s - pad); e = e + pad
        if e - s < min_len:
            continue
        e = min(e, s + max_len)
        merged.append((s, e))
    return merged

def main():
    # sanity-check ffmpeg early
    try:
        subprocess.run([FFMPEG, "-version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        logger.error("ffmpeg not found. Install it or `pip install imageio-ffmpeg`.")
        return

    if not RAW.exists():
        logger.error(f"Missing folder: {RAW} (put your downloaded videos here).")
        return
    vids = list(RAW.glob("*.*"))
    if not vids:
        logger.warning(f"No files found in {RAW}.")
        return

    # see if pyannote is usable; otherwise we'll use Silero
    use_pyannote = True
    try:
        import numpy  # noqa
        from pyannote.audio import Pipeline  # noqa
    except Exception as e:
        logger.warning(f"pyannote not available ({e}); falling back to Silero VAD.")
        use_pyannote = False

    for vid in vids:
        out_json = SEG / (vid.stem + ".speech.json")
        if out_json.exists():
            logger.info(f"Skip (already done): {out_json.name}")
            continue

        wav = SEG / (vid.stem + ".wav")
        to_wav16k(vid, wav)

        try:
            if use_pyannote:
                segs = run_pyannote_vad(wav)
            else:
                segs = run_silero_vad(wav)
        except Exception as e:
            if use_pyannote:
                logger.warning(f"pyannote failed on {vid.name} ({e}); retrying with Silero.")
                segs = run_silero_vad(wav)
            else:
                raise

        segs = merge_minmax(segs)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"video": str(vid), "wav": str(wav), "segments": segs}, f, ensure_ascii=False, indent=2)
        logger.info(f"VAD: {vid.name} -> {len(segs)} segments")

if __name__ == "__main__":
    main()
