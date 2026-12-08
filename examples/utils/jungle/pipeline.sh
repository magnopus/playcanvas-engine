#!/bin/zsh
# convert (if needed) -> bake -> manifest for the JungleRuins groups.
#   pipeline.sh terrain static trees plants sky canopy
# JUNGLE_RAW: export folder (raw GLBs + resized textures), GLTF_TOOLS: gltf-tools checkout,
# PY: python with usd-core + numpy + Pillow, JUNGLE_USD: the scene (JungleRuins/USD/JungleRuins_Karma.usda),
# JUNGLE_HDR: the dome HDR for 'sky' (JungleRuins/USD/kloppenheim_06_puresky_8k.hdr)
# RECONVERT=1 re-exports, EXPORT_ARGS passes extra usd2glb.py options (e.g. --forest-radius 1500),
# Meshlets are 255 vertices / 128 triangles (no mesh-shader limits apply; a 64-vertex cap
# halved the fill). BAKE_ARGS extra streamed-meshlets options (default --srgb-encoding uastc: ETC1S colour is blocky
# on the close-up stone). REUSE_TEXTURES=<previous bake folder> copies that bake's texture encodes
# instead of re-encoding them (a geometry-only rebake); it drops the embedded fallback images,
# which the meshlet path never samples
# 'canopy' bakes the leaf maps (canopy.py) into the output folder; CANOPY_ARGS passes its options,
# keep its --forest-radius in step with the trees export. 'sky' converts the dome HDR (sky.py) into
# the skybox, lighting HDR and sun direction (SKY_ARGS, default --to-sun = the 45 deg euler 45, 30, 0
# sun); run it before 'canopy', which bakes along that sun
set -u
setopt pipefail
PY=${PY:-python3}
HERE=${0:A:h}
RAW=${JUNGLE_RAW:-$PWD/jungle-raw}
OUT=${JUNGLE_OUT:-$HERE/../../assets/meshlets/jungle}
TOOLS=${GLTF_TOOLS:?set GLTF_TOOLS to the gltf-tools checkout}
mkdir -p $RAW $OUT
for g in "$@"; do
    echo "== $g $(date +%T)"
    if [[ $g == sky ]]; then
        $PY -u $HERE/sky.py --hdr ${JUNGLE_HDR:?set JUNGLE_HDR to the dome HDR} --out $OUT \
            ${=SKY_ARGS:---to-sun 0.35355,0.70711,0.61237} || echo "SKY FAILED"
        continue
    fi
    if [[ $g == canopy ]]; then
        $PY -u $HERE/canopy.py --out $OUT ${=CANOPY_ARGS:-} 2>&1 | grep -v "^  /root/\|^  splatted" || echo "CANOPY FAILED"
        continue
    fi
    if [[ ! -f $RAW/jungle_$g.glb || -n "${RECONVERT:-}" ]]; then
        $PY -u $HERE/usd2glb.py --out $RAW --groups $g ${=EXPORT_ARGS:-} 2>&1 | grep -v "^  /root/" \
            || { echo "CONVERT FAILED $g"; continue; }
    fi
    # gltf-tools reuses encodes only with --fallback-size 0 (it does not rebuild fallbacks)
    reuse=()
    if [[ -n "${REUSE_TEXTURES:-}" && -f $REUSE_TEXTURES/jungle_$g.glb ]]; then
        reuse=(--reuse-textures ${REUSE_TEXTURES:A}/jungle_$g.glb --fallback-size 0)
    fi
    rm -rf $OUT/jungle_$g.glb $OUT/jungle_${g}_meshlets $OUT/jungle_${g}_textures
    (cd $TOOLS && /usr/bin/time -l gltf-transform streamed-meshlets $RAW/jungle_$g.glb $OUT/jungle_$g.glb \
        --strip-source-geometry --no-tangents --max-vertices 255 --max-triangles 128 $reuse \
        ${=BAKE_ARGS:---srgb-encoding uastc} --config ./gltf-tools-plugin.js 2>&1 \
        | grep -E "streamed .* page|Processed|real|peak memory|rror|failed|reuse|re-encoding") || echo "BAKE FAILED $g"
    cp $RAW/jungle_$g.json $OUT/
    df -h ~ | tail -1 | awk '{print "  disk free", $4}'
done
$PY $HERE/manifest.py $OUT
echo "PIPELINE DONE $(date +%T)"
