#!/usr/bin/env bash
# Build docs/img/m6-fox-stock-vs-fast.webp: the stock clip and the fast-path clip side by side, each pane with an
# elapsed timer that replays the run's wall clock (sped up), then the clip itself. The two runs were made one after
# the other on the same machine, not at the same time; the header says so.
#
#   scripts/make_fox_compare.sh STOCK.mp4 STOCK_SECONDS FAST.mp4 FAST_SECONDS [OUT.webp]
#
# STOCK_SECONDS / FAST_SECONDS: the `real` wall clock of each run (from /usr/bin/time -l in its log).
# Needs ffmpeg with drawtext (libfreetype) and libwebp. Set FONT to a .ttf/.ttc file if the default is missing.
set -euo pipefail

if [ $# -lt 4 ]; then
  sed -n 2,9p "$0"
  exit 2
fi
STOCK_MP4=$1
STOCK_S=$2
FAST_MP4=$3
FAST_S=$4
OUT=${5:-docs/img/m6-fox-stock-vs-fast.webp}
FONT=${FONT:-/System/Library/Fonts/Helvetica.ttc}
SPEED=${SPEED:-40}       # timer runs this many times faster than real time
FPS=${FPS:-12}
PW=432                   # pane width; panes are 864x480 clips at half size
PH=240
CLIP=5.17                # clip length in seconds

calc() { python3 -I -c "print(round($1, 3))"; }
T_STOCK=$(calc "$STOCK_S / $SPEED")
T_FAST=$(calc "$FAST_S / $SPEED")
TOTAL=$(calc "$STOCK_S / $SPEED + $CLIP + 1.0")
FAST_TAIL=$(calc "$TOTAL - $FAST_S / $SPEED")
mmss() { python3 -I -c "s=$1 + 1e-6; print(f'{int(s // 60)}\\\\:{s % 60:04.1f}')"; }
DONE_STOCK="done in $(mmss "$STOCK_S")"
DONE_FAST="done in $(mmss "$FAST_S")"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

ft="fontfile=$FONT"
timer="text='%{eif\\:floor(t*$SPEED/60)\\:d}\\:%{eif\\:mod(floor(t*$SPEED)\\,60)\\:d\\:2}'"
title_style="fontcolor=white:fontsize=15:box=1:boxcolor=black@0.55:boxborderw=6:x=8:y=8"
timer_style="fontcolor=white:fontsize=22:box=1:boxcolor=black@0.55:boxborderw=6:x=w-tw-10:y=h-th-12"

cat > "$TMP/graph.txt" <<EOF
color=c=0x1b1b1b:s=${PW}x${PH}:r=${FPS}:d=${T_STOCK},
  drawtext=$ft:text='generating':fontcolor=0x9c9c9c:fontsize=16:x=(w-tw)/2:y=(h-th)/2,
  drawtext=$ft:$timer:$timer_style [a_gen];
[0:v] fps=${FPS},scale=${PW}:${PH},trim=duration=${CLIP},setpts=PTS-STARTPTS,
  tpad=stop_mode=clone:stop_duration=1,
  drawtext=$ft:text='$DONE_STOCK':$timer_style [a_clip];
[a_gen][a_clip] concat=n=2:v=1:a=0,
  drawtext=$ft:text='Stock\\: Turbo-v4 LoRA, 4 steps':$title_style [a];
color=c=0x1b1b1b:s=${PW}x${PH}:r=${FPS}:d=${T_FAST},
  drawtext=$ft:text='generating':fontcolor=0x9c9c9c:fontsize=16:x=(w-tw)/2:y=(h-th)/2,
  drawtext=$ft:$timer:$timer_style [b_gen];
[1:v] fps=${FPS},scale=${PW}:${PH},trim=duration=${FAST_TAIL},setpts=PTS-STARTPTS,
  drawtext=$ft:text='$DONE_FAST':$timer_style [b_clip];
[b_gen][b_clip] concat=n=2:v=1:a=0,
  drawtext=$ft:text='Fast path\\: pDMD 2 steps + switches':$title_style [b];
[a] pad=w=iw+8:h=ih:x=0:y=0:color=white [a_pad];
[a_pad][b] hstack=inputs=2,
  pad=w=iw+16:h=ih+70:x=8:y=38:color=white,
  drawtext=$ft:text='Same prompt and seed, run one after the other (not at the same time) on an Apple M6 Mac mini, 24 GB':fontcolor=0x191919:fontsize=15:x=10:y=12,
  drawtext=$ft:text='AI-generated with MiniMax H3':fontcolor=0x191919:fontsize=14:x=10:y=h-24,
  drawtext=$ft:text='Timers replay the wall clock of each run at ${SPEED}x speed. 864x480, 5 s, seed 43':fontcolor=0x666666:fontsize=13:x=w-tw-10:y=h-23,
  trim=duration=${TOTAL},format=yuv420p [out]
EOF

ffmpeg -hide_banner -loglevel error -y \
  -i "$STOCK_MP4" -stream_loop -1 -i "$FAST_MP4" \
  -/filter_complex "$TMP/graph.txt" -map '[out]' -an -map_metadata -1 \
  -c:v libwebp_anim -lossless 0 -quality ${QUALITY:-50} -compression_level 6 -loop 0 "$OUT"
ls -l "$OUT"
