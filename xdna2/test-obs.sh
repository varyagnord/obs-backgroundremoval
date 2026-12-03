#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
plugin=$(realpath -e -- "${1:?OBS plugin package}")
fixture=$(realpath -e -- "${2:?local video fixture}")
report=${3:?output directory}
still=
fps=${PP_OBS_FPS:-30}
case "$fps" in 30|60) ;; *) printf 'PP_OBS_FPS must be 30 or 60\n' >&2; exit 2 ;; esac
case "${PP_OBS_DEVICE:-npu}" in npu|gpu|cpu) ;; *) printf 'PP_OBS_DEVICE must be npu, gpu or cpu\n' >&2; exit 2 ;; esac
case "${PP_OBS_ENCODER:-x264}" in
    x264) output_mode=Simple ;;
    vaapi) output_mode=Advanced ;;
    *) printf 'PP_OBS_ENCODER must be x264 or vaapi\n' >&2; exit 2 ;;
esac
if [[ -n "${4:-}" ]]; then still=$(realpath -e -- "$4"); fi
(cd -- "$plugin" && sha256sum -c SHA256SUMS)
mkdir -p -- "$report"
report=$(realpath -e -- "$report")
config="$report/config"
obs_config="$config/obs-studio"
nested="$obs_config/plugin_config/obs-websocket"
profile="$obs_config/basic/profiles/PPMattingTest"
scenes="$obs_config/basic/scenes"
mkdir -p -- "$nested" "$profile" "$scenes" "$obs_config/plugins/obs-ppmatting-xdna" "$report/recordings"
cp -a --reflink=auto "$plugin/." "$obs_config/plugins/obs-ppmatting-xdna/"
python3 - "$nested/config.json" <<'PY'
import json
import secrets
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({
    "first_load": False,
    "server_enabled": True,
    "server_port": 4455,
    "alerts_enabled": False,
    "auth_required": True,
    "server_password": secrets.token_urlsafe(),
}))
PY
cat > "$profile/basic.ini" <<EOF
[General]
Name=PPMattingTest
[Video]
BaseCX=1920
BaseCY=1080
OutputCX=1920
OutputCY=1080
FPSType=0
FPSCommon=$fps
[Output]
Mode=$output_mode
[SimpleOutput]
FilePath=$report/recordings
RecQuality=Small
RecFormat2=mkv
RecEncoder=x264
[AdvOut]
RecType=Standard
RecFilePath=$report/recordings
RecFormat2=mkv
RecEncoder=ffmpeg_vaapi_tex
RecTracks=1
EOF
if [[ "$output_mode" == Advanced ]]; then
    printf '%s\n' '{"vaapi_device":"/dev/dri/renderD128","rate_control":"CQP","qp":22,"bf":0}' \
        > "$profile/recordEncoder.json"
fi
cat > "$obs_config/user.ini" <<'EOF'
[General]
FirstRun=true
ConfirmOnExit=false
[Basic]
Profile=PPMattingTest
ProfileDir=PPMattingTest
SceneCollection=PPMattingTest
SceneCollectionFile=PPMattingTest
EOF
cat > "$scenes/PPMattingTest.json" <<'EOF'
{
  "name": "PPMattingTest",
  "current_scene": "Scene",
  "current_program_scene": "Scene",
  "scene_order": [{"name": "Scene"}],
  "sources": [{"name": "Scene", "id": "scene", "versioned_id": "scene", "settings": {"items": []}}],
  "groups": []
}
EOF

# OBS WebSocket binds all addresses. Keep this test server in a loopback-only namespace.
unshare -Urn bash -s -- "$root" "$config" "$nested/config.json" "$fixture" "$report" "$still" <<'RUN'
set -euo pipefail
ip link set lo up
root=$1 config=$2 socket=$3 fixture=$4 report=$5 still=$6
log="$report/obs.log"
if [[ ${PP_OBS_TIMELINE:-0} == 1 ]]; then
    export PPMATTING_OBS_TIMELINE_DIR="$report/timelines"
    mkdir -p -- "$PPMATTING_OBS_TIMELINE_DIR"
fi
XDG_CONFIG_HOME="$config" "${PP_OBS_EXECUTABLE:-$root/obs-studio-ppmatting}" --multi --profile PPMattingTest --collection PPMattingTest \
    --disable-missing-files-check --disable-updater --minimize-to-tray --unfiltered_log > "$log" 2>&1 &
obs=$!
printf '%s\n' "$obs" > "$report/obs.pid"
cleanup() {
    if kill -0 "$obs" 2>/dev/null; then kill -TERM "$obs"; fi
    for ((attempt=0; attempt<50; attempt++)); do
        if ! kill -0 "$obs" 2>/dev/null; then break; fi
        sleep 0.1
    done
    if kill -0 "$obs" 2>/dev/null; then kill -KILL "$obs"; fi
    wait "$obs" || true
}
trap cleanup EXIT
for ((attempt=0; attempt<100; attempt++)); do
    if rg -q 'Startup complete' "$log" && rg -q 'Loaded scenes:' "$log"; then break; fi
    if ! kill -0 "$obs" 2>/dev/null; then tail -70 "$log" >&2; exit 1; fi
    sleep 0.2
done
rg -q 'Startup complete' "$log"
rg -q 'Loaded scenes:' "$log"
node "$root/verify-video.mjs" "$socket" "$fixture" "$report" "$log" "${PP_OBS_DEVICE:-npu}"
if [[ -n "$still" ]]; then
    node "$root/verify-obs.mjs" "$socket" "$still" "$report" "$log"
fi
RUN

recording=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["outputPath"])' "$report/obs-video.json")
ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=width,height,r_frame_rate,nb_read_frames -of json "$recording" > "$report/ffprobe.json"
python3 - "$report" "$fps" <<'PY'
import json
import sys
from pathlib import Path
from PIL import Image, ImageChops

report = Path(sys.argv[1])
probe, = json.loads((report / "ffprobe.json").read_text())["streams"]
assert (probe["width"], probe["height"], probe["r_frame_rate"]) == (1920, 1080, f"{sys.argv[2]}/1"), probe
assert int(probe["nb_read_frames"]) >= 300, probe
alpha = [Image.open(report / f"motion-{stage}.png").getchannel("A") for stage in ("start", "middle", "end")]
masks = []
for image in alpha:
    values = image.histogram()
    stats = {"transparent": values[0], "opaque": values[-1], "partial": sum(values[1:-1])}
    assert all(stats.values()), stats
    masks.append(stats)
assert any(ImageChops.difference(alpha[0], image).getbbox() is not None for image in alpha[1:]), \
    "The alpha mask did not follow the moving subject"
(report / "alpha.json").write_text(json.dumps(masks) + "\n")
PY
