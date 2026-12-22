#!/bin/bash
# First checks on a new GPU machine, after scripts/cloud_setup.sh: correctness first, then speed.
#
#   bash scripts/first_checks.sh <work dir>        e.g. /root/autodl-tmp/a082   (about 1-1.5 h on one GPU)
#   FROM=3 bash scripts/first_checks.sh <work dir>  only the speed runs (step 3), e.g. after a speed fix
#
#   1. kNN-VC against the official implementation (bshall/knn-vc), one real utterance
#   2. row 0 (original speech) through the official evaluation: EER and WER must match
#   3. speed of each kind of work on a small share, to plan the full runs
#      kNN-VC (row 1 config, 1/5 of libri_dev_trials_f), cascade (row 4, same share), WavLM conversion
#      training (200 steps of the row 5 config); the attacker ASV training time is read from the first
#      full evaluation instead (it is logged as "ASV training time").
# Speed runs use throwaway suffixes (_speedknn, _speedtts) and are removed at the end. The VoxCeleb1 test
# speakers' matching sets are built into the real pool cache, so the full pool build reuses them.
# Everything is logged to <work>/logs/first_checks.log; the numbers go to <work>/logs/first_checks.txt.
set -uo pipefail
W=${1:?usage: first_checks.sh <work dir>}
[ -d "$W" ] || { echo "FAIL: work dir not found: $W" >&2; exit 1; }
R=$W/vpc2024
[ -d "$R" ] || { echo "FAIL: vpc2024 dir not found: $R" >&2; exit 1; }
[ -f "$R/env.sh" ] || { echo "FAIL: env.sh not found: $R/env.sh" >&2; exit 1; }
CODE=$(cd "$(dirname "$0")/.." && pwd) || { echo "FAIL: cannot resolve code dir" >&2; exit 1; }
mkdir -p "$W/logs" "$W/wc" || { echo "FAIL: cannot create logs/wc dirs under $W" >&2; exit 1; }
OUT=$W/logs/first_checks.txt
cd "$R" || { echo "FAIL: cannot cd to $R" >&2; exit 1; }
set +u
source env.sh || { echo "FAIL: source env.sh failed" >&2; exit 1; }
set -u
cd "$CODE" || { echo "FAIL: cannot cd to $CODE" >&2; exit 1; }
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
[ "${FROM:-1}" -le 1 ] && : > "$OUT"
say() { echo "$*" | tee -a "$OUT"; }
now() { date +%s; }
rtf() {  # rtf <set> <suffix> <seconds>: audio seconds of the utterances written, divided by wall time
  python - "$R" "$1" "$2" "$3" <<'PY'
import math, sys
from pathlib import Path
r, s, suf, sec = Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
utt2dur = r / "data" / s / "utt2dur"
if not utt2dur.is_file():
    print(f"rtf failed: missing {utt2dur}", file=sys.stderr)
    sys.exit(1)
dur = {}
for line in utt2dur.read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) >= 2:
        dur[parts[0]] = float(parts[1])
wav_dir = r / "data" / f"{s}{suf}" / "wav"
done = sorted(p.stem for p in wav_dir.glob("*.wav")) if wav_dir.is_dir() else []
if not done:
    print(f"rtf failed: no output WAVs in {wav_dir}", file=sys.stderr)
    sys.exit(1)
matched = [dur[u] for u in done if u in dur]
if len(matched) != len(done):
    missing = [u for u in done if u not in dur][:5]
    print(f"rtf failed: {len(done) - len(matched)} WAVs missing from utt2dur (e.g. {missing})", file=sys.stderr)
    sys.exit(1)
if any(not math.isfinite(d) or d <= 0 for d in matched):
    print(f"rtf failed: non-positive or non-finite duration in {utt2dur}", file=sys.stderr)
    sys.exit(1)
a = sum(matched)
if not math.isfinite(a) or a <= 0:
    print(f"rtf failed: invalid total audio duration {a}", file=sys.stderr)
    sys.exit(1)
print(f"{len(done)} utterances, {a / 3600:.3f} h of audio in {sec / 3600:.3f} h: {a / max(sec, 1):.1f} x real time")
PY
}

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 || true)
say "== $(date '+%F %T') on ${GPU_NAME:-unknown GPU}"

if [ "${FROM:-1}" -le 1 ]; then
# 1. kNN-VC reference check
SRC=$(ls "$R"/data/libri_dev/wav/1272-128104-0000/*.wav 2>/dev/null | head -1)
TGT=$(ls "$W"/corpora/voxceleb1/wav/id10270/*/*.wav 2>/dev/null | head -5)
[ -n "$SRC" ] || { say "FAIL: missing source wav under $R/data/libri_dev/wav/1272-128104-0000"; exit 1; }
[ -n "$TGT" ] || { say "FAIL: missing target wavs under $W/corpora/voxceleb1/wav/id10270"; exit 1; }
python scripts/check_knnvc_reference.py --hub-dir "$W/knn-vc" --source "$SRC" --target $TGT 2>&1 | tail -3 | tee -a "$OUT"
KNN_RC=${PIPESTATUS[0]}
say "1. kNN reference check: exit $KNN_RC (0 = equal within 1e-3)"
[ "$KNN_RC" -eq 0 ] || { say "FAIL: kNN reference check failed (exit $KNN_RC)"; exit 1; }

# 2. row 0
t=$(now)
python -m a082.eval.vpc identity --vpc-root "$R" --sets libri_dev_enrolls,libri_dev_trials_f,libri_dev_trials_m,libri_test_enrolls,libri_test_trials_f,libri_test_trials_m,IEMOCAP_dev,IEMOCAP_test || { say "FAIL: vpc identity failed"; exit 1; }
python -m a082.eval.vpc run --vpc-root "$R" --suffix _orig --stages pre || { say "FAIL: vpc run (_orig) failed"; exit 1; }
say "2. row 0 evaluation (eval_pre): $(( $(now) - t )) s"
python -m a082.eval.vpc collect --vpc-root "$R" --suffix _orig --row 0 --json "$W/logs/row0_collect.json" | tee -a "$OUT"
COLLECT_RC=${PIPESTATUS[0]}
[ "$COLLECT_RC" -eq 0 ] || { say "FAIL: row 0 collect failed (exit $COLLECT_RC)"; exit 1; }
say "   paper: EER 10.511 / 0.931 / 8.761 / 0.418, WER 1.807 / 1.844 (each within 0.05)"
python - "$W/logs/row0_collect.json" <<'PY' || { say "FAIL: row 0 metrics out of tolerance (0.05)"; exit 1; }
import json, math, sys

def within_tolerance(value, reference):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and math.isclose(value, reference, rel_tol=0.0, abs_tol=0.05 + 1e-9)
    )

m = json.loads(open(sys.argv[1], encoding="utf-8").read())
if not isinstance(m, dict):
    print(f"row 0 check failed: expected JSON object, got {type(m).__name__}", file=sys.stderr)
    sys.exit(1)
exp_eer = {"dev_f": 10.511, "dev_m": 0.931, "test_f": 8.761, "test_m": 0.418}
exp_wer = {"dev": 1.807, "test": 1.844}
eer_map = m.get("EER") if isinstance(m.get("EER"), dict) else {}
wer_map = m.get("WER") if isinstance(m.get("WER"), dict) else {}
bad = []
for k, ref in exp_eer.items():
    v = eer_map.get(k)
    if not within_tolerance(v, ref):
        bad.append(f"EER.{k}={v!r} (expected {ref} +-0.05)")
for k, ref in exp_wer.items():
    v = wer_map.get(k)
    if not within_tolerance(v, ref):
        bad.append(f"WER.{k}={v!r} (expected {ref} +-0.05)")
if bad:
    print("row 0 check failed: " + "; ".join(bad), file=sys.stderr)
    sys.exit(1)
PY
fi
THREADS=$(python -c 'import a082; print(a082.threads())' 2>/dev/null || echo "unknown")
say "   CPU threads per process: $THREADS (cgroup quota or A082_THREADS)"

# A failed run may leave WAVs or last.pt that the normal pipelines would resume.
# Only these exact scratch paths belong to this benchmark.
clean_speed() {
  rm -rf -- "$R/data/libri_dev_trials_f_speedknn" "$R/data/libri_dev_trials_f_speedtts" \
    "$W/work/speed_transcripts" "$W/cache/pool_speed" "$W/wc/speed" "$W/wc/speed_target.pt" || {
    say "FAIL: cannot clean speed outputs"
    exit 1
  }
}
clean_speed

# 3a. VoxCeleb1 test speakers into the pool cache
[ -f configs/knn1.yaml ] || { say "FAIL: missing configs/knn1.yaml"; exit 1; }
[ -f configs/wc5.yaml ] || { say "FAIL: missing configs/wc5.yaml"; exit 1; }
[ -d "$W/corpora/voxceleb1/wav" ] || { say "FAIL: missing $W/corpora/voxceleb1/wav"; exit 1; }
python -m a082.knnvc.pool scan-voxceleb "$W/corpora/voxceleb1/wav" "$W/pool_vox1.json" || { say "FAIL: scan-voxceleb failed"; exit 1; }
python - "$W" <<'PY' || { say "FAIL: build pool_speed.json failed"; exit 1; }
import json, sys
from pathlib import Path
w = Path(sys.argv[1]); m = json.loads((w / "pool_vox1.json").read_text())
meta = (w / "corpora/voxceleb1/vox1/vox1_meta.csv").read_text().splitlines()
test = {l.split("\t")[0] for l in meta[1:] if l.strip().endswith("test")}
sub = {k: v for k, v in m.items() if k in test} or dict(list(m.items())[:40])
(w / "pool_speed.json").write_text(json.dumps(sub))
print(f"{len(sub)} test speakers")
PY
t=$(now)
python -m a082.knnvc.pool build "$W/pool_speed.json" "$W/cache/pool_vox1" || { say "FAIL: pool build failed"; exit 1; }
say "3a. pool build, VoxCeleb1 test speakers: $(( $(now) - t )) s"
mkdir -p "$W/cache/pool_speed" || exit 1
for f in "$W"/cache/pool_vox1/*.pt; do   # the speed run uses only these speakers
  [ -e "$f" ] || { say "FAIL: no .pt files built in $W/cache/pool_vox1"; exit 1; }
  ln -sf "$f" "$W/cache/pool_speed/" || exit 1
  ln -sf "${f%.pt}.frames" "$W/cache/pool_speed/" || exit 1
done

# 3b. kNN-VC speed
sed 's/^suffix:.*/suffix: _speedknn/' configs/knn1.yaml > "$W/knn_speed.yaml" || exit 1
t=$(now)
python -m a082.knnvc.anonymize --config "$W/knn_speed.yaml" --pool "$W/cache/pool_speed" --vpc-root "$R" \
  --sets libri_dev_trials_f --shard 0/5 > "$W/logs/speed_knn.log" 2>&1 || { say "FAIL: kNN-VC speed run failed"; exit 1; }
result=$(rtf libri_dev_trials_f _speedknn "$(( $(now) - t ))") || {
  say "FAIL: invalid or empty kNN-VC speed output"
  exit 1
}
say "3b. kNN-VC (row 1): $result"

# 3c. cascade speed (Whisper medium.en is downloaded on first use); no cached transcripts, or Whisper is skipped
[ -f "$W/cache/piper/en_US-libritts_r-medium.onnx" ] || { say "FAIL: missing Piper model $W/cache/piper/en_US-libritts_r-medium.onnx"; exit 1; }
t=$(now)
python -m a082.cascade.anonymize --vpc-root "$R" --piper-model "$W/cache/piper/en_US-libritts_r-medium.onnx" \
  --suffix _speedtts --transcripts "$W/work/speed_transcripts" --sets libri_dev_trials_f --shard 0/5 \
  > "$W/logs/speed_tts.log" 2>&1 || { say "FAIL: cascade speed run failed"; exit 1; }
result=$(rtf libri_dev_trials_f _speedtts "$(( $(now) - t ))") || {
  say "FAIL: invalid or empty cascade speed output"
  exit 1
}
say "3c. cascade (row 4): $result (includes the Whisper download)"

# 3d. WavLM conversion training speed and memory
SPK=$(python -c "import json, sys; m=json.load(open(sys.argv[1], encoding='utf-8')); print(max(m, key=lambda k: len(m[k])))" "$W/pool_speed.json") || { say "FAIL: cannot select speed target speaker"; exit 1; }
[ -n "$SPK" ] || { say "FAIL: empty speed target speaker"; exit 1; }
python -m a082.wavlm_conv.train prepare-target --manifest "$W/pool_speed.json" --pool "$W/cache/pool_speed" \
  --out "$W/wc/speed_target.pt" --speaker "$SPK" > "$W/logs/speed_wc.log" 2>&1 || { say "FAIL: prepare-target failed"; exit 1; }
sed 's/^steps:.*/steps: 200/; s/^name:.*/name: wc_speed/' configs/wc5.yaml > "$W/wc_speed.yaml" || exit 1
python -m a082.wavlm_conv.train train --config "$W/wc_speed.yaml" --vpc-root "$R" --target "$W/wc/speed_target.pt" \
  --manifest "$W/pool_speed.json" --out "$W/wc/speed" --log-every 50 --save-every 1000 >> "$W/logs/speed_wc.log" 2>&1 &
PID=$!; PEAK=0
while kill -0 $PID 2>/dev/null; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 || true); [ -n "$m" ] && [ "$m" -gt "$PEAK" ] 2>/dev/null && PEAK=$m; sleep 5
done
wait "$PID"
TRAIN_RC=$?
SPEED_METRIC=$(grep -o '[0-9.]* it/s' "$W/logs/speed_wc.log" | tail -1 || true)
say "3d. WavLM conversion training (row 5 config): ${SPEED_METRIC:-n/a}, peak GPU memory ${PEAK} MiB"
grep -E "Error|error" "$W/logs/speed_wc.log" | tail -2 | tee -a "$OUT" || true
[ "$TRAIN_RC" -eq 0 ] || { say "FAIL: WavLM speed training failed (exit $TRAIN_RC)"; exit 1; }

clean_speed
say "== done $(date '+%F %T'); full log: logs/first_checks.log"
