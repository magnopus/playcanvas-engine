#!/bin/zsh
# convert (if needed) -> bake -> drop the raw render GLB. Collision GLBs are copied next to the bake.
# Optional terrain clutter (grass, plants, rocks, trees; not part of the default scene):
#   CLUTTER=trees|all           also bake caldera_<r>_clutter.glb (trees) or caldera_<r>_clutter_all.glb (all);
#                               manifest.py lists the trees in scene.clutter.json
#   CLUTTER=trees CLUTTER_ONLY=1  bake only that, leaving the district's existing bake alone
set -u
setopt pipefail
# CALDERA: Caldera checkout, GLTF_TOOLS: gltf-tools checkout, PY: python with usd-core + numpy,
# CALDERA_OUT: bake folder (default examples/assets/meshlets/caldera; the example reads another
# through ?base=)
PY=${PY:-python3}
HERE=${0:A:h}
export CALDERA_RAW=${CALDERA_RAW:-$PWD/caldera-raw}
RAW=$CALDERA_RAW
export CALDERA_OUT=${CALDERA_OUT:-$HERE/../../assets/meshlets/caldera}
OUT=$CALDERA_OUT
TOOLS=${GLTF_TOOLS:?set GLTF_TOOLS to the gltf-tools checkout}
mkdir -p $RAW $OUT
free_gb() { df -g $1 | awk 'NR==2 {print $4}'; }
for r in "$@"; do
    echo "== $r $(date +%T)"
    # the raw GLB and the bake can sit on different volumes; both need room
    raw_free=$(free_gb $RAW)
    out_free=$(free_gb $OUT)
    if (( raw_free < 3 || out_free < 3 )); then echo "STOPPING: only ${raw_free} GB (raw) / ${out_free} GB (bake) free before $r"; break; fi
    if [[ -z "${CLUTTER_ONLY:-}" ]]; then
    # the previous bake goes first: disk is the constraint, and it is being replaced
    [[ -z "${NOBAKE:-}" ]] && rm -rf $OUT/caldera_$r.glb $OUT/caldera_${r}_meshlets $OUT/caldera_${r}_textures
    if [[ ! -f $RAW/caldera_$r.glb || -n "${RECONVERT:-}" ]]; then
        $PY -u $HERE/usd2glb.py --out $RAW $r 2>&1 | grep -v "^ *[0-9]* meshes" || { echo "CONVERT FAILED $r"; continue; }
    fi
    cp $RAW/caldera_${r}_collision.glb $OUT/
    if [[ -z "${NOBAKE:-}" ]]; then
        (cd $TOOLS && /usr/bin/time -l gltf-transform streamed-meshlets $RAW/caldera_$r.glb $OUT/caldera_$r.glb \
            --strip-source-geometry --no-tangents --config ./gltf-tools-plugin.js 2>&1 \
            | grep -E "streamed .* page|Processed|real|peak memory|rror|failed|mesh=.* prim=[0-9]+:") || echo "BAKE FAILED $r"
        # one EXT_mesh_gpu_instancing node per mesh instead of a JSON node per placement
        [[ -f $OUT/caldera_$r.glb ]] && $PY $HERE/instance_nodes.py $OUT/caldera_$r.glb
        [[ -f $OUT/caldera_$r.glb ]] && $PY $HERE/manifest.py 2>/dev/null
        [[ -f $OUT/caldera_$r.glb && -z "${KEEPRAW:-}" && $r != terrain ]] && rm -f $RAW/caldera_$r.glb
    fi
    fi
    if [[ -n "${CLUTTER:-}" ]]; then
        c=caldera_${r}_clutter; [[ $CLUTTER == all ]] && c=${c}_all
        rm -rf $OUT/$c.glb $OUT/${c}_meshlets $OUT/${c}_textures
        $PY -u $HERE/usd2glb.py --clutter $CLUTTER --clutter-only --out $RAW $r 2>&1 | grep -v "^ *[0-9]* meshes" || echo "CLUTTER CONVERT FAILED $r"
        if [[ -f $RAW/$c.glb ]]; then
            (cd $TOOLS && /usr/bin/time -l gltf-transform streamed-meshlets $RAW/$c.glb $OUT/$c.glb \
                --strip-source-geometry --no-tangents --config ./gltf-tools-plugin.js 2>&1 \
                | grep -E "streamed .* page|Processed|real|peak memory|rror|failed") || echo "CLUTTER BAKE FAILED $r"
            [[ -f $OUT/$c.glb ]] && $PY $HERE/instance_nodes.py $OUT/$c.glb
            [[ -f $OUT/$c.glb ]] && $PY $HERE/manifest.py 2>/dev/null
            [[ -f $OUT/$c.glb && -z "${KEEPRAW:-}" ]] && rm -f $RAW/$c.glb
        fi
    fi
    df -h $OUT | tail -1 | awk '{print "  disk free", $4}'
done
echo "PIPELINE DONE $(date +%T)"
