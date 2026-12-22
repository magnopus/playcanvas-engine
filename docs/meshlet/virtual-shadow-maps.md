# Directional virtual shadow maps for meshlets

## Volumetric lighting

[Tidal](../../examples/src/examples/graphics/meshlet-waterpark/example.mjs) uses the same
directional light for CameraFrame fog and virtual shadows. When the camera and light match,
the WebGPU fog pass samples the published atlas directly. The sun can leave `castShadows`
disabled. Other lights and cameras keep their existing shadow paths.

Surface depth alone misses empty space and sky rays. The demand pass marks a coarse level along
view rays out to the nearer of opaque geometry and the fog range, capped by the virtual shadow
distance. The histogram's high bit records volume coverage. Surface pixels retain priority for
slots and updates. The march checks the slot, signed tile, level and epoch on page crossings and
compares one light-space depth per step. Missing pages transmit light until published, so a
camera cut can briefly brighten the fog. PCSS remains a surface filter.

## Running the virtual sun

[Caldera](../../examples/src/examples/graphics/meshlet-caldera/example.mjs) and [Zorah](../../examples/src/examples/graphics/meshlet-zorah/example.mjs) now use virtual sun shadows by default on WebGPU. Both disable conventional shadow casting on the sun. Bistro keeps conventional cascades by default and offers a CameraFrame comparison.

- Open `/iframe/graphics_meshlet-caldera.html?deviceType=webgpu` or `/iframe/graphics_meshlet-zorah.html?deviceType=webgpu` on the examples server.
- Append `&shadows=0` for a visual baseline. Zorah also has a Shadows checkbox. Disabling skips demand and visibility sampling but retains the resources.
- Explicit `shadowDemand=1` or diagnostic `shadowCasters` modes below isolate the earlier experiments and disable virtual lighting. Omit those flags to see the shadows.

By default virtual receivers extend to the current CameraFrame far plane. Use a positive `shadowdist` in metres to limit coverage for comparison. The previous defaults were 1500 for Caldera and 300 for Zorah. Bistro uses this setting in virtual mode and keeps its existing range for conventional cascades. Spot and point lights retain their local light ranges.

The page table reserves 16 levels of 32×32 tiles. The active count follows the distance, screen-space pitch and outermost projected frustum corner. Each axis reserves one tile of margin for snapping the eye to a tile boundary. Level zero still uses 1/64 m texels. At level 15 the guaranteed light-plane reach is 952,320 m per axis. The depth clear represents the sky at the far plane and is excluded before marking. The physical slot count and refresh budget stay fixed as coverage grows.

[Receiver marking](../../src/scene/meshlet/meshlet-shadow-demand.js) feeds a CPU slot allocator via asynchronous readback. The next available frame traverses a combined cut with sphere bounds and renders whole admitted pages into scratch depth. [Publication](../../src/scene/meshlet/shaders/meshlet-virtual-shadow-wgsl.js) converts depth to light-space metres and writes a persistent 3072×2823 R32F atlas (33 MiB including metadata). The page table and reverse slot keys share the texture. A signed coordinate, level-specific page ID and generation check protect against rolling window aliases, eviction and invalidation.

The two admission words identify which of up to 64 reservations succeeded. A failed batch retries in smaller groups, then at coarser caster detail with the same page footprint. Reservation tickets prevent late failures from releasing new owners. Caster movement and sun rotation invalidate the cache. Streaming keeps the previous depths during a burst and schedules a refresh after 12 quiet frames.

Only lit meshlet materials receive the directional visibility term. Casters use opaque depth, including cutout silhouettes. The virtual caster cut uses both the shadow texel error and the requesting camera's projected error. This keeps simplified terrain and rocks from casting angular shadows onto their own finer visible geometry. Repeated budget failures relax both tests. A shared cut uses the finest requested camera threshold in the batch.

Lighting reconstructs the geometric receiver plane from screen derivatives before divergent page lookup. Four texture gathers supply a 4×4 footprint for a subtexel-interpolated tent filter. Each tap biases depth toward the light for the local slope, with extrapolation limited near grazing angles. The two guard texels keep all taps inside the physical slot. Missing pages search coarser resident levels, then return fully lit. No coarse level is guaranteed, so camera cuts and streaming can expose temporary gaps. The HUD counts reservations before admission feedback. Raster totals include rejected attempts and retries.

In 1280×720 Chrome WebGPU checks, the starting views settled with zero missing requests and zero reported fallback on Caldera (2 and 4 GiB geometry pools) and Zorah. Matched on/off captures showed shadows, and neither conventional shadow path was enabled. These are stationary checks. The performance results below predate virtual lighting and include the conventional maps where indicated.

## Directional PCSS

Append `&pcss=1` to Caldera or Zorah, or `&virtual=1&pcss=1` to Bistro. The default remains the four-gather tent filter. The examples pass the component's underlying `Light` into `MeshletShadowDemand`. Passing a plain node keeps the tent filter. Keep conventional sun casting disabled. A device where PlayCanvas falls back from `SHADOW_PCSS_32F` also keeps the tent.

| Light setting | URL parameter | PCSS example default |
|---|---|---:|
| `shadowBlockerSamples` | `blockers` | 16 |
| `shadowSamples` | `samples` | 16 |
| `penumbraSize` | `penumbra` | 0.00465 |
| `penumbraFalloff` | `falloff` | 1 |

For linear falloff, size is the ratio of filter radius to blocker separation along the light direction. The default approximates the sun's angular radius. Try `&penumbra=0.015` for more visible softness. With zero blocker samples, size is a fixed radius in metres. Changing filter settings reuses the existing depth pages. The shader shares the conventional WGSL Vogel disk and penumbra curve. By default the rotation at each screen pixel stays fixed.

Virtual filtering limits blocker search to six texels and filtering to twelve. Taps beyond the two-texel guard validate the adjacent page's signed coordinates, ID and epoch. Missing neighbours are excluded from the average. The tent handles empty searches and radii up to 1.5 texels. A conservative ray bound against the expanded caster box skips the search when even the farthest possible blocker would use the tent. Wide penumbras can show noise, especially at low sample counts, and clip-level transitions can change the world-space limit.

### Temporal sampling

For Caldera and Zorah try `&pcss=1&blockers=4&samples=8&pcssTemporal=1`. Set `pcssTemporal=0` to compare fixed sampling. The virtual receiver rotates the blocker and filter disks independently using the first two channels of the renderer's per-view blue noise jitter. The centre blocker tap stays fixed. CameraFrame resolves the result through its existing TAA history. Unjittered views supply zero offsets. Toggling the shader variant keeps cached pages intact.

We measured display brightness RMS error against fixed 64+64 with TAA on, at 1280×720 on M3 Max WebGPU. Each mode followed the same 128-frame Halton cycle. We sampled 12 consecutive frames at rest and 12 during a short camera move. Water and SSAO were off. Zorah used chunks 003 and 004 at 0.6 render scale. We kept pixels where the two fixed 16+16 repeats agreed within one brightness level and at least one candidate differed from the reference by two or more. Errors are on a 0–255 scale, lower is better. The wider test also includes a filter-only rotation experiment in the selection mask. Compare columns within a row.

| Scene and penumbra size | Camera | Fixed 4+8 | Rotating 4+8 | Fixed 16+16 |
|---|---|---:|---:|---:|
| Caldera 0.00465 | Still | 4.88 | 4.75 | 4.40 |
| Caldera 0.00465 | Moving | 3.93 | 4.57 | 4.06 |
| Zorah 0.00465 | Still | 5.72 | 3.58 | 3.39 |
| Zorah 0.00465 | Moving | 4.13 | 4.44 | 3.74 |
| Caldera 0.015 | Still | 3.38 | 2.14 | 2.40 |
| Caldera 0.015 | Moving | 2.95 | 3.10 | 2.39 |
| Zorah 0.015 | Still | 6.34 | 3.76 | 3.89 |
| Zorah 0.015 | Moving | 3.77 | 3.76 | 2.31 |

At rest, rotating 4+8 matched or beat fixed 16+16 for the wider penumbra on this metric. Frame-to-frame fluctuations were higher. For example, the RMS change in stationary Zorah error at size 0.015 was 1.22 versus 0.84. Moving views consistently favoured 16+16. Rotating only the filter in the wider test reduced moving error to 2.99 on Caldera and 3.66 on Zorah, still above 16+16. Rotation remains optional. These separate runs had substantial GPU clock variation and should only be used for quality comparisons.

### Filter cost

Chrome 159, WebGPU on M3 Max, 1280×720 output. Caldera used a 4096 MiB pool. Zorah used a 0.6 scale with chunks 003 and 004. At each of 120 positions on each route, the camera stayed fixed while all three filters rendered, cycling through all six orders. One switch frame per filter was discarded. Values are median paired changes in GPU frame time relative to the tent at the same pose. The sun used size 0.00465 and falloff 1.

| Route | 4 blocker / 8 filter | 16 blocker / 16 filter |
|---|---:|---:|
| Caldera close | +0.29 ms | +1.58 ms |
| Caldera aerial | +0.14 ms | +0.15 ms |
| Zorah courtyard | +0.44 ms | +1.19 ms |
| Zorah distant | +0.07 ms | +0.13 ms |

The distant Zorah route covers little geometry. Courtyard timings varied widely. The 95th percentile frame times were 28.05, 30.42 and 33.39 ms for tent, 4/8 and 16/16 respectively. These timings cover warm shader variants and exclude first compilation.

## Camera range measurements

At 1280×720 in Chrome 159 WebGPU on the M3 Max, the same profiling build alternated the previous distance and the camera far plane. Each path used four adjacent pairs of 60-frame round trips, reversing order each pair, with 12 settling frames before each block. GPU change is the median of four paired differences in block medians. Visible pages are mean requests. Zorah uses the local two-chunk bake at 0.6 render scale.

| Route | Range in metres | Visible pages | GPU change |
|---|---:|---:|---:|
| Caldera close | 1500 → 60000 | 109.9 → 110.1 | −0.05 ms |
| Caldera aerial | 1500 → 60000 | 21.9 → 52.3 | +0.90 ms |
| Zorah courtyard | 300 → 1000 | 50.9 → 51.0 | −0.02 ms |
| Zorah distant | 300 → 1000 | 2 → 6 | +0.36 ms |

The near differences are within timing noise. One Zorah pair crossed a large change in GPU speed (+4.35 ms). The distant Zorah model covered only about 1700 receiver pixels. Caldera aerial grew from 274k to 595k receiver pixels. Separate cold camera cuts to the aerial view reported misses through frame 5 instead of frame 1 (zero-based), with three raster overflows retried. The new levels add 32 KiB of histogram readback per sample and 36 KiB of atlas metadata.


## Virtual versus conventional sun shadows

Measured on an Apple M3 Max with Chrome 159.0.8154.59, headless WebGPU, the profiling engine and a 1280×720 output. Caldera used a 4096 MiB geometry pool and native resolution. Zorah used its default 0.6 render scale with TAA. For the conventional runs the browser loaded the example source from `261195f5c` against the same engine. Caldera used four cascades in a 2048² map with refresh intervals of 1, 1, 2 and 2 frames. Zorah used a single 8192² cached map fitted to scene bounds. Virtual runs used the default 512 slots and a 32-page refresh budget.

Each run moved out and back for 200 warm-up frames, settled for 70 frames, held for 120 frames and moved out and back in 360 frames. The final camera cut revisited the endpoint. The camera advanced by frame index. The same pose sequence was used in both modes.

- Caldera moved linearly from (5.021, 122.046, −110.727) to (−4.473, 115.593, −206.134), looking at (4.527, 112.593, −220.134) on the rocky hillside.
- Zorah started at the hero camera (55.34, 6.45, 0.32). At progress t from 0 to 1 the offset was (−13t, −2t, 2 sin(πt)), with a fixed look vector (−8.96, −0.65, 0.21).

GPU frame time spans the first through last GPU timestamp. The separate shadow pass sum includes conventional shadow culls and depth draws or virtual marking, traversal, overlap, admission, emission, indexing, raster, validation and publication. Filtering and lookup run in the forward material and count toward the whole frame. Pass timestamps can overlap on Apple GPUs. Subtracting the pass sum from the frame time would give a misleading estimate of lighting cost.

For the controlled comparison, Chrome's frame limit and vsync were disabled and the benchmark waited for queue completion between renders. All reported GPU samples were matched by render version. This isolates GPU execution with one frame in flight. It does not predict browser FPS. Times in milliseconds, lower is better.

### Timings with both simplification corrections

The rebuilt profiling engine includes the caster and receiver offsets for virtual shadows. Both modes used this same build. We ran the controlled test twice for each scene and mode, reversing the order for the second pair. All 720 moving and 240 stationary GPU reports per configuration matched by render version and camera pose. The table pools individual frames, including slow frames. Durations are in milliseconds.

| Scene and mode | Stationary mean | Moving mean | Moving median | Moving p95 | Moving shadow pass sum | Moving meshlet draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Caldera cascades | 6.11 | 6.11 | 5.84 | 8.06 | 4.08 | 0.70 |
| Caldera virtual | 5.13 | 5.01 | 4.68 | 7.90 | 0.85 | 1.50 |
| Zorah cached 8192² | 9.99 | 11.31 | 8.16 | 28.08 | 0.34 | 6.72 |
| Zorah virtual | 10.89 | 13.50 | 10.08 | 37.59 | 0.09 | 8.49 |

| Scene | Conventional move 1 | Virtual move 1 | Conventional move 2 | Virtual move 2 |
| --- | ---: | ---: | ---: | ---: |
| Caldera | 5.74 | 4.98 | 6.48 | 5.04 |
| Zorah | 9.51 | 13.26 | 13.10 | 13.74 |

Caldera used 18% less GPU time on average while moving and 16% less while stationary. The dedicated shadow pass sum fell by 79%, but shaded meshlet draws grew from 0.70 to 1.50 ms. Traversal accounted for 0.56 ms of the 0.85 ms virtual pass sum. The moving p95 improved by only 0.16 ms and the ordering varied between runs.

Zorah used 19% more GPU time on average while moving and 9% more while stationary. The cached map redrew on 8 of 720 moving frames, all in the second run. Those redraws averaged 30.78 ms in dedicated shadow passes. The virtual path traversed casters on 41 frames. None of the 36 slowest virtual frames ran caster traversal. Meshlet draws and TAA were both more expensive in the virtual runs, so these results cannot isolate the cost of the new bias calculations. Profile forward lighting at a fixed pose with identical geometry before optimising page emission for Zorah.

The 45-frame camera cut in each run revisited a warmed endpoint. Conventional and virtual mean GPU times respectively were 6.55 and 3.71 ms for Caldera, and 21.71 and 31.04 ms for Zorah. These values include all frames after the cut in that window and do not measure cold atlas creation.

### Earlier timings before the simplification corrections

| Scene and mode | Stationary mean | Moving mean | Moving p95 | Moving shadow pass sum | Moving meshlet draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| Caldera cascades | 6.00 | 5.90 | 7.89 | 3.85 | 0.675 |
| Caldera virtual | 4.22 | 4.33 | 7.30 | 0.76 | 1.19 |
| Zorah cached 8192² | 8.69 | 10.59 | 27.56 | 0.00 | 6.44 |
| Zorah virtual | 11.64 | 9.66 | 14.45 | 0.08 | 5.68 |

Caldera's moving mean fell by 1.57 ms (27%). The dedicated shadow pass sum fell by 80%, with some cost shifting into shaded draws. Traversal accounted for 0.495 ms, marking for 0.093 ms and rasterisation for 0.091 ms per moving frame.

Zorah's conventional map was already cached and did not redraw during either measured phase. The moving mean favoured virtual by 0.93 ms, but the moving median favoured conventional (8.06 vs 8.81 ms). The conventional run had a slow tail and the virtual run was slower when stationary. This is inconclusive for Zorah. Both the virtual lookup and conventional comparison filtering are part of the meshlet draws.

Treat these as single matched route comparisons. Separate normal 60 Hz runs were sensitive to system state. Caldera's moving virtual mean ranged from 5.28 ms before the refresh change to 11.59 ms after it, while TAA alone changed from 1.21 to 3.73 ms. These are not an isolated measurement of the patch. Unrestricted submission without a queue wait also starved asynchronous page readbacks, with only two traversal frames on the Caldera move. Those runs are excluded.

### Checking intermittent shadow loss

In separate diagnostic runs, the GPU atlas metadata was read after publication each frame. For each receiver histogram bin we checked the table pointer, signed tile coordinates, page ID and epoch, then tried parent pages using the same rules as lighting. These proportions refer to marked receiver pixels. They measure whether a depth page was available, not whether the depth itself was correct. A missing page can only cause visible brightening where a caster would actually shadow that receiver.

Previously, 12 quiet frames after a streaming burst, the entire slot allocator reset. A new page could overwrite a still-visible page before its replacement was ready. The shader correctly refused the stale pointer, leaving a lit patch where no coarser entry survived. In the original Caldera replay, 3 of 360 moving frames had more than 1% uncovered receivers, peaking at 4.18%. The CPU miss metric alone could reach 100% even while many old mappings were usable.

Streaming now marks reservations for in-place refresh. New holes get first use of the budget, refreshed pages keep their slots through rejection and only complete GPU writes replace old depths. Changes to the light basis, caster transforms or world layout still invalidate the generation. Caldera's repeated 360-frame replay had zero uncovered receivers, with up to 4.02% using coarser depth. On the first, faster approach, coarse coverage peaked at 22.51%.

Zorah had zero uncovered receivers on the repeated move in both diagnostic runs. On the first approach the original run peaked at 1.32% uncovered, versus zero in the repeat. Up to 7.37% used coarser depth on that first approach. There is still no guaranteed coarse map. Rapid movement into unseen regions, changing geometry detail, unsupported alpha cutouts and changes between clip levels can still cause visible changes. A successful lookup does not verify the caster silhouette.

### Self-shadowing when the camera changes detail

A resident depth can still be wrong for the current camera cut. A 1138×934 Caldera flight at device pixel ratio 2 reproduced triangular patches on the rock face during approach and retreat, even with zero reported missing pages. The virtual depth pass now applies the same world-space simplification error offset as the conventional directional caster. It adds the cluster error times the instance's largest axis scale to light-space depth, converted to the batch's depth range. This covers coarse casters on approach.

On retreat, a finer cached caster can lie above a newly simplified receiver. Virtual lighting subtracts the receiver's own world-space cluster error from its comparison depth using the flat material word where possible. Neither adjustment moves the page address or changes the caster footprint. Zero-error clusters retain the existing slope and texel bias. The trade-off is that very coarse cuts can lose tight contact shadows. See [the corrected timings](#timings-with-both-simplification-corrections) for the current comparison.

To reproduce, fly along the line from (−26.793, 123.033, −171.414) towards (4.527, 112.593, −220.134) until about 6 m away. Retreat to 16 m without clearing the atlas and inspect the sunlit rock faces.

### Zorah repeat after the simplification corrections

We repeated Zorah alone in four fresh Chrome sessions, first virtual then conventional and then in reverse order. The rebuilt engine, profiling settings and all camera poses matched the preceding test. The table uses GPU milliseconds. Each mode includes 720 moving frames and 240 stationary frames.

| Mode | Stationary mean | Moving mean 1 | Moving mean 2 | Moving pooled mean | Moving median | Moving p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached 8192² | 9.23 | 10.11 | 11.36 | 10.73 | 8.10 | 28.28 |
| Virtual | 10.45 | 10.15 | 13.67 | 11.91 | 9.56 | 30.98 |

The virtual moving mean was 11% higher in the repeat, compared with 19% in the previous measurement. Both pairs favoured conventional shadows on median frame time. The first pair was almost tied on mean time. In the second virtual run, all 82 frames over 16.67 ms occurred in the last 120 frames of the return leg. That section had no caster traversal. Meshlet drawing and TAA both slowed down. The test cannot establish whether unrelated system activity contributed. Keep the two runs separate when diagnosing the spikes.

### Zorah forward shader breakdown on the two-chunk bake

The local `scene.all.json` includes only chunks 003 and 004. These results apply to that subset. The former fixed 8192² map needed one redraw in 720 moving frames in the preceding repeat. Streaming could invalidate it, but camera movement alone cost almost nothing in shadow generation. The forward shader still sampled it every frame.

We kept both maps resident and switched only the meshlet material shaders on an M3 Max in Chrome 159. The opening view rendered at 768×432 with jitter disabled. Three interleaved rounds measured 12 frames per variant per round after four settling frames. Residency stayed at 5,432 geometry pages with 237,906–237,908 rendered meshlets. No caster traversal or directional redraw occurred during sampling. Values are pooled median GPU milliseconds for the two meshlet draw phases combined, including vertex and raster work. Differences estimate the cost of each shader change, including compiler effects.

| Opening view | Draw ms |
| --- | ---: |
| No meshlet sun shadows | 4.74 |
| Conventional, one hardware comparison sample | 4.79 |
| Conventional, PCF3 with four comparison samples | 4.79 |
| Virtual, diagnostic attenuation using only the flat error input | 5.73 |
| Add clip level and page table | 5.76 |
| Add reverse key validation | 5.87 |
| Add a nearest depth comparison | 5.92 |
| Use one bilinear gather | 5.94 |
| Use the full slope-corrected tent, keeping lighting live | 6.09 |
| Production virtual, with lighting early exit | 6.09 |
| Full virtual with a cheap stand-in for the vertex error | 6.08 |
| Full virtual without the extra varying or receiver error bias | 5.13 |

The virtual path added about 1.30 ms over conventional PCF3. Addressing and validation accounted for about 0.14 ms. Depth sampling and filtering added about 0.22 ms, of which about 0.17 ms was the upgrade from a nearest comparison to the slope-corrected filter. The conventional filter increment was below the noise floor. The largest change was the 0.96 ms saved by removing the flat `vMeshletShadowError` input and its bias. A cheap replacement using the same input retained nearly all the cost. This suggests investigating varying layout and bandwidth before reducing filter quality. Preserve the simplification bias when testing alternative layouts. The diagnostic variants change the image.

Longer runs showed a large unexplained slowdown even with shadows off, from roughly 4.8 to 17.5 ms in the opening view. A second settled pose 13 m along the path ran in the slower regime, with 13.05 ms unshadowed, 13.28 ms conventional and 15.77 ms virtual. Removing the varying and bias reduced the latter to 14.23 ms. Keep those timings separate. Neither test measures the full 19-chunk export.

### Packing the receiver error into the material row

Both values are constant across a triangle. The vertex shader reserves the low bits of the flat material word for the row index and rounds the non-negative world-space error up before replacing those bits. The fragment shader masks the index for every material access and recovers the error by clearing the index bits. This preserves zero and never reduces the receiver bias. It can slightly increase separation. The maximum relative increase for a normal float is below 0.0123% on Caldera (920 rows, 10 bits) and 0.0002% on this Zorah bake (9 rows, 4 bits). Above 65,536 rows the shader keeps the original full-precision varying. The caster offset, page selection and slope-corrected filter are unchanged.

On the M3 Max, reusing the pick slot or pairing two full-width values in a vector left the Zorah opening draw at 6.10 ms. A single word with a half-float error measured 5.03 ms in that exploratory test. The final implementation keeps the full exponent and uses the available mantissa bits instead.

Two fresh Chrome 159 sessions per scene and variant ran the same route in opposite test orders. The two profiling builds differ only in receiver packing. The output was 1280×720, with native Caldera and 0.6-scale Zorah (chunks 003 and 004). Values below are GPU milliseconds, pooled across 720 moving and 240 stationary frames per row. Draw times combine both meshlet phases. Frames following a cut are excluded.

| Scene | Receiver | Moving draw median | Moving frame median | Moving mean | Moving p95 | Stationary frame median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Caldera | Separate | 1.48 | 4.91 | 5.19 | 8.10 | 5.04 |
| Caldera | Packed | 1.31 | 4.56 | 4.98 | 8.02 | 4.74 |
| Zorah | Separate | 6.00 | 9.63 | 11.97 | 31.18 | 10.25 |
| Zorah | Packed | 5.01 | 8.70 | 11.51 | 28.92 | 9.08 |

Moving median draw time fell 11.2% on Caldera and 16.5% on Zorah. Median GPU frame time fell 7.1% and 9.7% respectively. Both orders favoured packing on those medians. Zorah again showed long stretches of slower frames. Its moving means went from 13.29 to 12.07 ms in the first pair and from 10.65 to 10.96 ms in the second. The pooled mean improvement is less reliable than the draw medians.

For the rock regression check, the camera approached from 59 m to 6 m and backed out to 16 m without clearing the atlas. At 17 poses, we captured full precision, packed, then full precision again at 2276×1868 with TAA and SSAO disabled. The dark triangular patches did not reappear in the inspected views. Across the captures 0.149% of pixels changed between full and packed, compared with 0.148% between repeated full-precision frames. At pixels where the two full-precision samples agreed, 0.0031% of all image pixels differed by more than 8/255 in any channel in the packed sample. Three 1280×720 native Zorah poses gave 0.0090% by that last measure. Streaming and visibility can still change between captures. This checks the known reproduction and does not rule out every temporal artifact.

A separate 16 m view at the same high resolution initially measured 1.41 ms for the full-precision draw and 1.78 ms for packed across two rounds. A ten-round alternating repeat at that pose measured 1.68 and 1.39 ms respectively (120 frames per variant). Round medians varied considerably, so the close-up result alone is inconclusive.

### Bistro with CameraFrame and local shadows

Open `/iframe/graphics_meshlet-streaming.html?deviceType=webgpu&virtual=1&grid=0&reference=0&local=both`. Omit `local` for just the sun, or choose `spot` or `point`. Omit `virtual` for the conventional sun. The isolated scene excludes the bunny grid and the standard-material reference sphere. CameraFrame supplies the same reciprocal scene depth used by Caldera and Zorah.

Only the directional sun uses virtual pages. Local lights still use the clustered atlas, with one conventional view per spot and six per point. Keep meshlet shadow casting enabled for local lights while disabling conventional casting on the virtual sun itself. The example reserves the local faces separately. Cluster allocation checks the meshlet pass's own draws because the borrowed World layer can have lights but no regular meshes.

Chrome 159 on M3 Max, 1280×720, Bistro v2. A warmed 240-frame out-and-back street flight measured 4.06 ms median GPU time with two conventional cascades, 3.24 ms with the full-precision virtual receiver and 3.16 ms with the packed receiver. No local lights were active in these runs. Packing alone had a small effect. Across eight alternating rounds at each of two fixed poses the median meshlet draws changed from 1.62 to 1.53 ms and 1.39 to 1.39 ms. Performance varied by round.

With the packed virtual sun fixed, the table compares the same active local lights with and without their own shadow casting. Each cell uses 120 stationary frames split across two blocks in reverse order, in GPU milliseconds. Passes can overlap and GPU clocks varied, so the columns are not additive.

| Local lights | Views | Frame without local shadows | Frame with local shadows | Local caster culls | Local atlas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spot | 1 | 3.45 | 3.88 | 0.75 | 0.38 |
| Point | 6 | 2.70 | 6.01 | 3.16 | 0.62 |
| Both | 7 | 3.02 | 6.06 | 3.60 | 0.32 |

The original local light defaults produced visible self-shadowing on the street. The example uses depth bias 0.2 and normal offsets of 0.02 for the spot and 0.01 for the distance-scaled point comparison. With the same sun and both light intensities, enabling local shadow attenuation darkened 79,114 pixels and brightened 10 by more than 8/255 in the final test. Repeating the isolated point view after changing the lighting still changed 6,569 pixels by that threshold. This check establishes attenuation direction, not temporal stability.

## Historical conventional shadow costs

The [Caldera example](../../examples/src/examples/graphics/meshlet-caldera/example.mjs) used one 2048² depth map split into four 1024² quadrants. At 32 bits per texel the whole target is 16 MiB. The two nearest cascades refresh every frame. The other two alternate, with early refresh on invalidation or drift. That normally means three meshlet traversals per world and 3,145,728 texels of viewport area per frame. Actual fragment work depends on coverage and overdraw.

The bigger problem is detail. Using the [current split and sphere fit](../../src/scene/renderer/shadow-renderer-directional.js), a 45° vertical field of view, 16:9 aspect, 0.5 m near plane, 1500 m shadow distance and 0.5 split distribution gives these nominal light-space pitches.

| Cascade | Far split | Metres per texel |
| --- | ---: | ---: |
| 0 | 189.5 m | 0.363 |
| 1 | 388.8 m | 0.670 |
| 2 | 663.9 m | 1.128 |
| 3 | 1500 m | 2.606 |

Each pitch is the diameter of the enclosing sphere divided by 1024. A 10 cm feature close to the camera is narrower than one texel in the nearest cascade. Before committing to virtualisation, compare against a higher cascade distribution and shorter first split at the same 16 MiB. Zorah has a different baseline. Its fixed 8192² depth map uses 256 MiB but can cost almost nothing to redraw once settled. Compare memory and quality there as well as time.

### Caldera flight measurements

Local headless Chrome 159, WebGPU, 1920×1080 viewport, 4096 MiB geometry budget, full 8027 m forward route, profiling build bf902eee4. HEAD 261195f5c adds a light deletion fix. The route keeps the sun alive. One run per configuration. The harness enables detailed GPU passes, which changes dispatch grouping. Frame times include streaming and scheduling. The [GPU profiler](../../src/platform/graphics/webgpu/webgpu-query-set.js) uses the span from first to last timestamp because passes overlap. Never sum pass timings to estimate savings.

| Speed | Sun shadows | GPU mean | Frame p95 | Frame p99 | Geometry pages fetched |
| --- | --- | ---: | ---: | ---: | ---: |
| 60 m/s | Off | 7.83 ms | 17.4 ms | 17.7 ms | 26,350 |
| 60 m/s | Scheduled cascades | 11.96 ms | 17.5 ms | 19.5 ms | 25,761 |
| 350 m/s | Off | 5.38 ms | 17.2 ms | 19.2 ms | 25,744 |
| 350 m/s | Scheduled cascades | 6.83 ms | 17.2 ms | 19.0 ms | 25,530 |

At 60 m/s the observed difference was 4.13 ms, with 1.78 ms reported for directional rasterisation. At 350 m/s those figures were 1.45 ms and 0.97 ms. The differences include caster selection, shading, streaming interactions and run-to-run variation. Lint ran during part of the final 60 m/s shadows-on flight, so treat that result as provisional. Even unrelated passes varied substantially across runs. These figures give an order of magnitude for comparison and cannot establish a speedup. All four flights evicted zero geometry pages. The benchmark does not test geometry eviction pressure at this budget.

On the earlier cascade revision, to reproduce with a matching profiling build and local Caldera assets, run the following with and without `--shadows` at both speeds. Ensure the port is free so the harness starts its own server.

```sh
npm run bench:caldera -- --port 5587 --headless --engine prf --passes forward --speed 60 --timeout 260 --shadows
```

## How many pages might be needed?

Use 128² physical depth tiles with a two-texel border on all sides for the existing [PCF3 filter](../../src/scene/shader-lib/wgsl/chunks/lit/frag/lighting/shadowPCF3.js). The usable interior is 124². Render geometry into the border too. The atlas holds the coarse fallback and fine tiles so the sampler can stay bound across both paths.

| Depth atlas | Depth footprint | Total slots | Fine slots after reserving a 1024² fallback |
| --- | ---: | ---: | ---: |
| 2048² | 16 MiB | 256 | 192 |
| 3072² | 36 MiB | 576 | 512 |
| 4096² | 64 MiB | 1024 | 960 |

Start with 3072² for the feasibility test. Also measure 2048² at equal depth memory. Eight levels of 32×32 virtual tiles at 16 bytes per entry take 128 KiB. A request bitset takes 1 KiB. These estimates exclude scratch buffers, dirty lists, indices, caster records and driver overhead.

### Synthetic receiver footprint

This is a geometric model, separate from the GPU measurements. A level camera looks down −Z over a flat infinite plane from 12 m with Caldera's sun rotation (50°, 35°, 0°). Sample pixel centres at 1920×1080 for 61 poses at 60 Hz. Ignore sky and view depths beyond 1500 m. For focal length f = 540 / tan(22.5°) and pixel centre (u, v), intersect the ground at depth d = 12f / (v − 540), lateral offset x = (u − 960)d / f and forward distance z = d + distance travelled. Project onto the light plane at (x cos 35° + z sin 35°, (z cos 35° − x sin 35°) cos 50°), with the grid anchored at zero.

Choose the smallest pitch in 2^level / 64 metres, levels 0 through 7, at least k × d / f, clamped at both ends. Count distinct (level, floor(light XY / (124 × pitch))) keys. Average over the 60 transitions. New keys are absent from the immediately preceding pose. Older cached pages may still be reusable.

| Speed | Target k | Mean visible tiles | Mean new tiles/frame | Peak new tiles/frame |
| --- | ---: | ---: | ---: | ---: |
| 60 m/s | 1 | 351.0 | 5.6 | 8 |
| 350 m/s | 1 | 348.4 | 32.0 | 35 |
| 60 m/s | 2 | 125.3 | 1.5 | 4 |
| 350 m/s | 2 | 123.3 | 8.7 | 13 |

At 60 m/s and k = 1, one sample per 4×4 block at its centre gives 300.3 tiles, about 15% fewer than full resolution. Distant ground is easy to undersample. Start with all pixels and deduplicate keys within a workgroup. Measure any reduction against that reference. The model excludes walls, vegetation, turns, streaming changes, bias, hysteresis and page invalidation. It predicts neither real cache hit rates nor GPU time.

At a cap of 32 refreshed tiles/frame the viewport area is 524,288 texels, one sixth of three cascade quadrants. A cold 351-tile set needs at least 11 frames to fill. Doubling the cap halves the approximate recovery time. The coarse map must already provide useful shadows during recovery.

Turning matters too. In the same full-resolution model, rotating from −Z toward +X by 90° over one second in place at k = 1 gives 11.4 new pages/frame on average and a peak of 49. A fixed 32-tile cap can fall behind even without translation. Prioritise tiles by screen coverage and time waiting. Track fallback pixels as well as missing pages.

## Receiver diagnostic on real scenes

Enable `?shadowDemand=1` in meshlet-caldera or meshlet-zorah. The example statistics show the latest completed sample. The diagnostic reads CameraFrame reciprocal depth after the final opaque draw, including phase 2. A perspective camera and a fixed sun are required. Each pixel contributes to one target tile, without normal offset or filter dilation. The clip pitch uses the rendered depth texture height, so render scale affects demand.

The GPU combines counts per 8×8 workgroup. A four-entry asynchronous queue transfers 16,385 counters per sample to the CPU for simulation. Each completed sample checks the prior cache, protects requested residents and fills the highest-coverage misses within the update budget, evicting the oldest unused entries. The next sample sees these updates. Skipped samples stretch the simulated latency. Fallback is the fraction of receiver pixels without their requested tile, including those that could use a coarser cached level. The simulation assumes every scheduled update succeeds. It excludes caster cost, geometry changes and atlas allocation.

Run the Caldera benchmark with `--param shadowDemand=1` added to the command above. Use `--param shadowSlots=192`, `--param shadowUpdates=64` or `--param shadowPitch=2` for the alternatives. The forward and mountain passes log aggregates over completed samples after settling. The output JSON also records coverage per level and mean gap in sampled frames for resident pages that return after an absence. The Zorah load benchmark reports its last sample.

One 350 m/s Caldera forward flight per configuration, 1920×1080, profiling build, cascades on. The marking pass averaged 0.118–0.124 ms on the GPU, excluding readback and simulation. Between two and five samples were skipped per flight.

| Slots | Refresh cap | Target pixels | Visible tiles/frame | Updates/frame | Fallback pixels |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 32 | 1 | 175.87 | 16.97 | 3.52% |
| 192 | 32 | 1 | 175.88 | 16.54 | 4.90% |
| 512 | 64 | 1 | 175.29 | 17.33 | 3.13% |
| 512 | 32 | 2 | 68.00 | 5.62 | 2.32% |

The settled Zorah hero view at default TAA render scale had 89 visible tiles, 97 cached and zero misses in the final sample. Use 512 slots and 32 updates as the initial caster-cost experiment. Retain the two-pixel option as a pressure response. Test real caster overlap and recovery from cuts before sizing a physical atlas.

## Caster traversal and geometry duplication

Enable `?shadowCasters=1` to include receiver diagnostics and run a [count-only shadow cut](../../src/scene/meshlet/meshlet-shadow-probe.js). Use `&shadows=1` on Caldera for the geometry residency used in these measurements. Examples report lifetime mean estimated submissions per completed sample and the ratio of total submitted triangles to total unique triangles. Caldera's forward and mountain benchmarks report per-route counters in `shadowCasters`. Zorah's load benchmark additionally reports a settled cold fill in `load.coldCasters`.

```sh
npm run build:prf:esm
npm run bench:caldera -- --port 5587 --headless --engine prf --passes forward,mountain --speed 350 --shadows --param shadowCasters=1 --out /tmp/caldera-casters.json
npm run bench:caldera -- --port 5587 --headless --engine prf --example zorah --load --param shadowCasters=1 --out /tmp/zorah-casters.json
```

Append `--param shadowPitch=2` for the coarser variant. For the slower flight use `--passes forward --speed 60`. The probe uses the receiver's 512-slot, 32-refresh defaults. The normal light still renders. Extra scratch memory for the diagnostic includes a private claim plane and root list per world, a selected-meshlet buffer and up to 4 MiB of cut queue per world. None of this is reserved when the probe is disabled.

### What gets counted

The probe freezes signed tile addresses, pitch and camera position when a receiver histogram resolves. It replays one queued batch per frame against geometry resident at replay time. This adds readback latency. It leaves geometry and texture streaming feedback alone. Idle batches add a zero sample and skip the GPU work. A dropped batch is excluded and counted separately. Only receiver refreshes generate work here. Future invalidations from geometry streaming and dynamic casters would add work.

In the original combined mode each world runs one traversal across all dirty levels. The [tile tests](../../src/scene/meshlet/shaders/meshlet-shadow-probe-wgsl.js) project cell, instance, replacement group and meshlet spheres along the entire light direction onto guarded squares. The DAG uses the finest overlapping texel rate per group with the director's shadow error multiplier and geometry pressure. Off-tile dependencies use the finest batch rate and the existing off-volume refund. After cone culling the GPU counts all surviving meshlets touching at least one tile. It charges every triangle in each meshlet once per intersected tile. This conservatively estimates full meshlet submissions before triangle clipping or depth rejection. There is no virtual atlas, index expansion or rasterisation in these timings.

For a meshlet with T triangles touching N tiles across L levels, unique triangles increase by T, per-level triangles by T × L and estimated submissions by T × N. Cross-level duplicates are T × (L − 1) and same-level duplicates are T × (N − L). Uniqueness is per instance and batch. The same geometry in two frames counts twice. Timestamps cover the existing cull chain through cut selection, then the overlap and counting dispatch. They exclude CPU simulation, clears outside the compute passes and readback.

### Caldera results

Headless Chrome WebGPU, 1920×1080, 4096 MiB geometry pool, one run per case. Timings are GPU means over profiler samples, including idle frames. The geometry means include zero-work samples. Queue entries include root chunks and carry-forward tasks. They are a measure of traversal work, not a count of distinct DAG nodes.

| Route | Pitch | Tiles | Queue entries | Unique triangles | Submissions | Amplification | Traversal | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward 60 m/s | 1 | 3.17 | 6,756 | 53,380 | 57,747 | 1.08× | 0.466 ms | 0.010 ms |
| Forward 350 m/s | 1 | 16.97 | 30,013 | 260,531 | 314,880 | 1.21× | 0.430 ms | 0.011 ms |
| Mountain 350 m/s | 1 | 7.25 | 15,974 | 140,578 | 163,283 | 1.16× | 0.603 ms | 0.015 ms |
| Forward 350 m/s | 2 | 5.61 | 26,311 | 205,523 | 222,810 | 1.08× | 0.367 ms | 0.009 ms |

At 60 m/s, 8,003 completed samples included 1,084 idle batches. Receiver readback skipped 12 frames. The simulated fallback rate was 0.096% of receiver pixels. Submission demand was 217,702 triangles at p95 and 1.74 million at peak. There were 3,242 group decisions waiting for geometry. The large reduction in triangles relative to the fast flight did not yield a proportional reduction in GPU traversal time.

The one-pixel fast forward run had 897,630 submissions at p95 and 3.07 million at peak. About 89% of duplicate triangles came from neighbouring tiles at the same level. Two-pixel pitch reduced average submissions by 29%, but peak submissions reached 4.17 million. The fast forward, mountain and coarser forward runs respectively recorded 2,551, 388 and 636 group decisions waiting for missing geometry. These groups retain coarser detail. No roots were unready, batches dropped or capacities exceeded in these runs. GPU time varied even when the measured geometry was lower. Use repeated matched runs for optimisation decisions.

### Zorah cold fill

After visible geometry settles, reset only the simulated tile cache and collect 30 completed samples at the stationary hero pose with default TAA render scale. Totals below span the fill. The peak is one batch. Index traffic assumes three 32-bit indices per triangle.

| Pitch | Tiles | Active batches | Unique triangles | Submissions | Amplification | Peak triangles | Peak index writes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 91 | 5 | 46.23 M | 60.48 M | 1.31× | 31.70 M | 363 MiB |
| 2 | 36 | 3 | 28.93 M | 57.37 M | 1.98× | 55.09 M | 630 MiB |

Cross-level overlap caused 67% and 83% of duplicate triangles respectively. Neither run dropped batches or hit selection limits. There were 571 and 231 group decisions waiting for finer geometry even after settling, since the probe cannot request missing caster detail. These estimates describe the resident cut.

### Paired per-level traversal

Replace `shadowCasters=1` in either benchmark with `shadowCasters=levels` for independent cuts or `shadowCasters=compare` for the paired measurement. In comparison mode each world traverses the nonempty levels from finest to coarsest, then runs the combined reference on the same frozen tiles, camera and resident geometry. Page priority and the total refresh budget stay fixed. Each cut gets the full queue and selection capacity. Check both `limited` and `combinedLimited` before comparing.

The cuts share the world's probe scratch buffers. Each has separate compute uniforms so later writes cannot change an earlier dispatch. Counters are copied before scratch reuse. One extra bit per instance–meshlet pair records the union across levels, cleared once before the split cuts and again before the reference. Only the first atomic claim adds to unique geometry. Different LOD meshlets count as different geometry even when they represent the same surface.

For each mode, duplicates equal submitted minus unique triangles. Compare `emitted - triangles` against `combinedEmitted - combinedTriangles`. Subtracting unique triangles from `perLevel` or `combinedPerLevel` isolates the cross-level part. All table entries run from combined to split. Negative percentages indicate savings. Caldera shows means per completed sample at 350 m/s, Zorah totals over a settled cold fill. One paired WebGPU run per case, using the settings above.

| Scene | Pitch | Duplicate triangles | Change | Submitted triangles | Change | Queue work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Caldera forward | 1 | 54,292 → 52,266 | −3.7% | 314,640 → 311,250 | −1.1% | +6.3% |
| Caldera mountain | 1 | 22,684 → 19,818 | −12.6% | 165,189 → 161,933 | −2.0% | +7.4% |
| Caldera forward | 2 | 16,711 → 15,751 | −5.75% | 220,414 → 218,630 | −0.8% | +3.9% |
| Zorah | 1 | 14.25 M → 8.09 M | −43.2% | 60.42 M → 54.12 M | −10.4% | +24.2% |
| Zorah | 2 | 28.44 M → 10.97 M | −61.4% | 57.37 M → 43.91 M | −23.5% | +54.8% |

**Caldera.** At pitch 1, forward and mountain averaged 3.53 and 2.53 level cuts per sample. Traversal alone rose from 0.411 to 1.277 ms and 0.620 to 1.551 ms respectively. At pitch 2, forward traversal rose from 0.317 to 0.802 ms. The profiler sums repeated passes and excludes scratch clears and copies. Cross-level duplicates fell 27% and 47%, but same-level duplicates fell only 0.8% and 2.5%. Keep the combined cut for flight and investigate tighter projected bounds for neighbouring tiles.

**Zorah.** Pitch 1 refreshed 90 tiles in five active batches (17 level cuts). Pitch 2 refreshed 36 tiles in two active batches (eight cuts). Cross-level duplicates fell 62% and 71%. At pitch 2, unique triangles actually increased from 28.93 M to 32.94 M because the independent LOD cuts select different meshlets. The split peaks still reached 28.26 M and 41.68 M triangles, equivalent to 323 and 477 MiB of expanded index writes. Zorah measures geometry and queue work only. A GPU time win remains unproven.

No caster batches dropped or hit capacity in either mode. Some refinements waited on nonresident geometry. Absolute totals vary with streaming and receiver timing, so use the paired reference in each run. These measurements exclude the cost and quality of rendering the pages.

### Projected caster bounds

Use `--param shadowCasters=bounds` in the benchmark commands above for a combined cut or `--param shadowCasters=levelBounds` for independent level cuts. Both run a sphere reference followed by projected overlap on the **same selected meshlets**. Traversal, LOD, cone rejection, tile addresses and guard bands stay fixed within each pair. The projected pass uses a second private bitset so both passes can count unique instance–meshlet pairs across levels. No asset format changes are required.

After the sphere broad phase the [projected test](../../src/scene/meshlet/shaders/meshlet-shadow-probe-wgsl.js) decodes each candidate meshlet's vertices once per cut using the resident page layout. It transforms them into light space and takes minima and maxima along X, Y, X+Y and X−Y. The four intervals enclose every triangle under directional projection. The guarded tile's diagonal half-extents are twice its axial half-width. Reject disjoint intervals and retain edge contacts with a floating-point margin. This octagonal bound still includes gaps between triangles. Counts charge the whole meshlet to each surviving tile.

One paired WebGPU run per row. Caldera shows means over completed samples at 350 m/s. Zorah shows totals for a settled cold fill. Each arrow compares sphere → projected within a row. Streaming and tile sets can vary across rows. Duplicates equal `sphereEmitted - sphereTriangles` and `emitted - triangles` respectively. A meshlet missing all tiles after tightening also leaves the unique set, so the decrease in total submissions includes both fewer duplicates and fewer unique triangles.

| Scene | Cut | Pitch | Duplicate triangles | Change | Submitted triangles | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Caldera forward | Combined | 1 | 54,298 → 27,190 | −49.9% | 316,048 → 262,559 | −16.9% |
| Caldera mountain | Combined | 1 | 22,371 → 11,433 | −48.9% | 164,102 → 139,748 | −14.8% |
| Zorah fill | Combined | 1 | 13.99 M → 11.62 M | −17.0% | 59.96 M → 56.51 M | −5.8% |
| Zorah fill | Per level | 1 | 8.11 M → 6.24 M | −23.1% | 54.18 M → 50.87 M | −6.1% |
| Zorah fill | Combined | 2 | 28.39 M → 26.64 M | −6.2% | 57.31 M → 55.36 M | −3.4% |
| Zorah fill | Per level | 2 | 10.97 M → 9.63 M | −12.2% | 43.91 M → 42.18 M | −3.9% |

**Caldera.** Same-level duplicates fell 51.9% forward and 52.0% on the mountain route. Mean overlap GPU time rose from 0.011 to 0.130 ms forward and 0.013 to 0.176 ms on the mountain route. The shared traversal took 0.423 and 0.570 ms respectively. Forward saved approximately 0.61 MiB of potential 32-bit index writes per sample. Test the cost of computing bounds once per resident meshlet and instance for a fixed sun against the memory and invalidation cost of storing them.

**Zorah.** Combined-cut overlap time summed over the fill rose from 0.169 to 2.455 ms at pitch 1 (five active batches) and from 0.100 to 1.412 ms at pitch 2 (three). Per-level timestamps covered only four of five and one of two active batches respectively, so the partial sums in the JSON cannot be compared as fill totals. Geometry counts include all batches. Even with independent levels and tighter bounds, the largest batches would write about 304 MiB and 458 MiB of indices. At pitch 2 the combined cut retained 98% of its cross-level duplicates. Most overlap there survives tighter bounds.

No caster batches were dropped, capacity limited or missing roots. Some refinements waited for nonresident pages. Timings cover diagnostic compute passes including counter writes. The sphere reference runs first and writes fewer counters. Actual raster cost, shadow quality and end-to-end savings remain unmeasured.

## Bounded geometry emission and scratch rasterisation

Use `shadowCasters=raster` for projected bounds or `shadowCasters=rasterSphere` for sphere-only overlap. Both use one combined cut per world. The diagnostic [draws real depth](../../src/scene/meshlet/meshlet-shadow-raster.js) alongside the scene's existing shadows. It does not sample the scratch texture in lighting or publish virtual page mappings.

```sh
npm run build:prf:esm
npm run bench:caldera -- --port 5587 --headless --engine prf --passes forward,mountain --speed 350 --shadows --param shadowCasters=raster --out /tmp/caldera-raster.json
npm run bench:caldera -- --port 5587 --headless --engine prf --example zorah --load --param shadowCasters=raster --out /tmp/zorah-raster.json
```

### Allocation and draw sequence

- The overlap pass writes a 64-bit page mask per selected meshlet and accumulates per-page triangle and copy counts across all worlds. Every early reject resets its mask. No geometry is decoded twice for tile assignment.
- The [admission shader](../../src/scene/meshlet/shaders/meshlet-shadow-raster-wgsl.js) rejects incomplete cuts, then walks scheduled pages in receiver order. Reserve space only if **all** copies of a page fit both remaining budgets. A later small page can still fit after a rejection. Each batch shares 65,536 records (1 MiB) and 4,194,304 triangles (48 MiB of 32-bit indices). The arena and a 1024² depth texture (4 MiB) total 53 MiB, plus eight bytes per selection slot per world, small argument and counter buffers and the earlier traversal scratch.
- Each world compacts admitted pairs into records, using the bucket word for the tile. The existing index writer expands corners to packed record and vertex indices. A per-page cursor tracks each world's contiguous index range. One indexed indirect draw per scheduled page uses a 128² viewport and scissor, including the two-texel border. Rejected pages have zero indices. Worlds reuse record storage after drawing, with a shared light-space depth range and a clear before the first world only.
- A separate validation pass samples every eighth texel along both axes and counts writes in rejected or unused tiles. This is a smoke test. It cannot establish correct silhouettes or detect all boundary errors. Meshlets surviving the cone test rasterise two-sided with solid depth, including masked materials. Alpha testing, persistent storage, retries, coarse fallback, bias, filtering and page-table lookup remain outside this experiment.
- The receiver simulation still schedules as if every refresh succeeded. Rejected pages are absent from scratch depth. The demand fallback percentage therefore excludes these rejections. Use `rasterPages / tiles` for admission and `rasterTriangles / emitted` for geometry coverage. `rasterOverflow` counts batches with skipped pages, including incomplete cuts. `limited` counts traversal capacity failures.

### GPU timings

Headless Chrome WebGPU profiling build. Default pitch, 512 simulated slots, up to 32 refreshes per batch. One run per variant, so comparisons include run-to-run variation in residency and scheduling. All times are milliseconds. The sum includes traversal, overlap, admission, record emission and draw arguments, index expansion and depth rasterisation. GPU pass spans can overlap. These sums exclude receiver marking, scratch clears outside passes, validation, CPU replay and readback. They do not measure an end-to-end frame time saving.

**Caldera** at 350 m/s, 1920×1080, 4096 MiB geometry pool, conventional shadows enabled. Times and submitted geometry are per-frame means including idle frames. Pages are route totals.

| Route | Bounds | Pages drawn / requested | Triangles | Traverse | Overlap | Admit | Emit | Indices | Raster | Sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward | Sphere | 23,147 / 23,147 | 314,826 | 0.410 | 0.014 | 0.008 | 0.016 | 0.026 | 0.111 | 0.584 |
| Forward | Projected | 23,110 / 23,110 | 262,360 | 0.455 | 0.147 | 0.009 | 0.015 | 0.028 | 0.117 | 0.772 |
| Mountain | Sphere | 9,980 / 9,980 | 163,213 | 0.606 | 0.017 | 0.008 | 0.018 | 0.033 | 0.116 | 0.798 |
| Mountain | Projected | 9,976 / 9,976 | 140,466 | 0.570 | 0.179 | 0.009 | 0.017 | 0.032 | 0.111 | 0.918 |

The sphere variant was cheaper on both routes. Projecting every candidate's vertices saved triangles, but the index and raster passes together moved by less than 0.01 ms. Use spheres as the initial flight baseline.

**Zorah** at the settled hero pose, 2048 MiB geometry pool. Totals over 30 samples including all five active batches in each run. The profiler observer collects every resolved frame even when several arrive between animation frames.

| Bounds | Pages drawn / requested | Triangles drawn / requested | Traverse | Overlap | Admit | Emit | Indices | Raster | Sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 30 / 90 | 12.86 M / 60.42 M | 2.476 | 0.423 | 0.037 | 0.135 | 0.933 | 2.625 | 6.630 |
| Projected | 34 / 90 | 12.73 M / 56.94 M | 2.450 | 2.564 | 0.037 | 0.133 | 0.832 | 2.565 | 8.581 |

Three batches exceeded the output budget in both runs. These timings cover partial fills only. Increasing the refresh limit to 64 in a separate projected stress test also hit a traversal limit in one of four active batches, with just 16 of 91 pages admitted overall. Keep the geometry caps and test deferred refreshes with progressively coarser caster LOD for pages too large to fit even in an empty batch.

Across the four default runs, generated indirect index counts equalled three times the admitted triangle counts. All runs produced depth and the grid check found zero writes outside admitted pages. No default batch dropped or hit a traversal limit. Some refinements waited for streamed geometry.

### Compute rasterisation

By default the [compute raster](../../src/scene/meshlet/shaders/meshlet-shadow-raster-wgsl.js) draws the pages. It replaces the 1024² depth scratch, the index arena, the index pass and the per-page viewport draws. Admission, record emission, the depth axis, publishing and validation are unchanged. Set `MeshletShadowRaster#rasterMode` to `'hardware'` to restore the draw path. You can reach it through `shadowDemand.casters.raster` or `MeshletVirtualShadow#rasterMode`. Caldera and Zorah also accept `?vsmRaster=hardware`. A change applies from the next batch and frees the other path's resources.

How the compute raster works:

- **Scratch.** A u32 buffer holds one 128² block per scheduled page in batch order, 4 MiB for 64 pages. A clear pass resets only the batch's pages to the bits of depth 1.0.
- **Dispatch.** Each world dispatches indirectly, one 64-lane workgroup per emitted (meshlet, page) record.
- **Vertices.** The lanes transform the meshlet's vertices into the page's pixel space. Rows follow the hardware path's `RENDERTARGET_ORIGIN_BOTTOM` atlas, so row 0 is the +up edge. Positions snap to 1/256 pixel. Depth uses the same cluster-error offset away from the light.
- **Triangles.** Each lane rasterises one triangle over its bounding box. Triangles whose box covers more than 64 pixel centres go to a workgroup queue. The whole workgroup then rasterises them, one row per lane, walking only the span that the edges leave.
- **Raster rules.** Both sides are drawn with no bias. Depth outside [0, 1] is dropped, as hardware clipping does. `atomicMin` of the depth bits keeps the nearest sample, matching the LESSEQUAL test.
- **Edges.** Edge functions are floating point, built from a canonical endpoint order. Two triangles sharing an edge therefore get exactly negated values, and the top-left rule gives each sample on that edge to exactly one of them. This holds for any triangle size; a 32-bit fixed-point edge function would overflow. Every product-sum on the edge path is an explicit `fma`. The two triangles can take different code paths (a lane's small triangle, the workgroup queue), and a compiler that contracted `a * b + c` on one path but not the other would round them differently and could leave a pinhole on the shared edge.
- **Limits.** Without an index arena, admission allows 262,144 records (`COMPUTE_MAX_COPIES`, 4 MiB) against the hardware path's 65,536. The triangle budget per batch (`computeTriangleLimit`, default `COMPUTE_MAX_TRIANGLES`) bounds only a batch's work, and therefore the worst frame of a cold fill. Its default of 4,194,304 is the hardware path's budget, see the timings below.
- **Statistics.** The check pass also totals the indices the emit passes reserved, so the probe's `rasterIndices` stays three times the admitted triangles in both modes.

Memory: the hardware path allocates a 4 MiB depth texture, a 48 MiB index arena and 1 MiB of records (53 MiB). The compute path allocates a 4 MiB scratch and 4 MiB of records (8 MiB). The net saving is about 45 MiB.

**Parity.** The parity check rasterised the same emitted records with both paths in hardware mode and compared texel by texel:

| Scene | Texels compared | Coverage mismatches | Depth difference > 1e-4 of the depth range |
| --- | ---: | ---: | ---: |
| Zorah | 14.0 M | 14 | 381 |
| Caldera | 83.8 M | 14 | 1,817 |
| Zorah, with `fma` edges | 18.6 M | 29 | 494 |

The depth range is 160 m on Zorah and 4.1 km on Caldera. The remaining depth differences are ties on silhouette edges.

**Published atlases.** After full cold fills at the Zorah hero pose with `taa=0`, at the default limits:

- Both paths admitted the same pages (27 overflowed batches each, 52 against 51 fill frames).
- Compute and the hardware fill that admitted the same pages agree on all 280 pages to within 16 of 2.87 M texels. Images differ on 0.002% of pixels by more than 16 levels, the same as two hardware fills. This holds for the tent filter and for PCSS.
- Admission differs slightly between runs. A hardware fill that overflowed 26 batches instead of 27 differs from both by about 3,000 texels in 3 pages.
- With an 8 M triangle budget, compute overflows only 3 batches and draws the pages the hardware path retried at coarser caster LOD at full detail. That changes 0.13% of pixels, as finer self-shadowing on carved stone.
- On Caldera one texel in 6.0 M differs in coverage.

**Timings.** All measurements used Chrome 159 on an M3 Max at 3024×1594 with the dev engine. Variants alternated within one page. Cold fill means the cache is reset every 30 frames. Compare only within a run: the GPU's state drifted between runs, and Zorah's frame median ranged from 10 to 16 ms.

Frame GPU medians at equal admitted work are the main result. Compute is neutral there. The no-detail Zorah run and the second Caldera run shared the GPU with another browser tab (Caldera frames took 15–16 ms instead of 9.6 ms), so only their differences within the run are meaningful:

| Run | Hardware | Compute, 4 M budget | Compute, 8 M budget | Triangles admitted per frame (4 M) |
| --- | ---: | ---: | ---: | ---: |
| Zorah, pass detail, 3 rounds | 10.477 ms | 10.423 ms (−0.05, lower in all rounds) | 10.757 ms (+0.28, higher in all rounds) | 2.05 M against 2.08 M |
| Zorah, no detail, 4 rounds | 11.177 ms | 11.027 ms (−0.15, lower in 3 of 4) | 11.385 ms (+0.21) | 2.09 M against 2.07 M |
| Caldera, no detail, 3 rounds | 9.632 ms | 9.582 ms (−0.05) | | 754 k both |

An 8 M budget fills Zorah in fewer frames (34–49 against 55–80) but costs 0.2–0.3 ms on every fill frame, and its worst raster frame rose from 1.2–1.3 ms to 1.7–2.0 ms. A 16 M budget filled in 38 frames with 3.6 ms raster frames. Raise `computeTriangleLimit` only when fill latency matters more than frame time.

Per-pass costs per million admitted triangles are secondary. On this Apple GPU the pass timestamps overlap: in the compute variants part of the raster's cost moves into the next pass (`MeshletVisExport1` rose from 4.3 to 6.4–6.8 ms with pass detail on). Never sum pass timings to estimate a frame saving.

| Scene | Hardware (indices + raster) | Compute raster |
| --- | ---: | ---: |
| Zorah | 0.065 + 0.192 ms | 0.168 ms |
| Caldera | 0.061 + 0.231 ms | 0.351 ms, plus 0.066 ms page clear |

Caldera's terrain casters have large triangles, so its compute raster passes cost about 20–30% more per triangle than the hardware path (0.562 against 0.367 + 0.080 ms in a second, 6-round run). At frame level the difference is within noise. The `fma` edges cost the same as plain expressions there: 0.562 against 0.569 ms per million triangles over 6 alternating rounds. The workgroup queue gives one lane per row, so a wide sliver one or two rows high is walked by a single lane. Splitting queued rows across lanes is the next thing to try there.

A rotating camera (yaw ±45°) did not give a like-for-like comparison. Even with the cache reset at each switch, the compute variant rasterised fewer pages per frame (0.61 against 0.91) than the hardware variant, so no claim is made for it. A static pose rasterises nothing, so the two paths are identical there.

The real benefits are about 45 MiB of memory, no index arena or index pass, and four times the record limit. The GPU time is the same.

An `atomicLoad` test before `atomicMin` cost about 25% on Caldera and made no difference on Zorah, so it was removed. Thresholds of 4 and 16 for the workgroup queue were slower than 64. Thresholds of 64 and 256 performed the same. 32-lane workgroups performed the same as 64.

## Original design proposal and outstanding work

Limit the experiment to one camera, one fixed directional light, static opaque meshlet casters, PCF3 and a sampleable final opaque depth attachment. Use the existing directional path for unsupported scenes, including mixed unsupported casters. Keep local lights and WebGL unchanged. The [Unreal virtual shadow map design](https://dev.epicgames.com/documentation/en-us/unreal-engine/virtual-shadow-maps-in-unreal-engine) is a useful reference for receiver requests and cached clipmaps. The scheduling here follows PlayCanvas's forward lighting order.

### Frame order and ownership

1. **Before lighting, consume last frame's requests on the GPU.** A cache per light and camera belongs above the world directors. A single atlas and page table cover all worlds. Anchor XY in light space and snap each clipmap window to pages. Index a rolling 32×32 table per level by wrapped coordinates. Verify the full signed page coordinates and light generation on every hit. A camera moving across a page boundary should retain overlapping pages. Keep light-space depth bounds stable across frames, derived from the union of caster and receiver bounds. Invalidate the generation if the projection changes.
2. **Reserve a coarse map.** Fit the 1024² region to a stable volume covering the shadow distance and filter margin, with guard space for motion. Refresh before the camera leaves its valid region, on cuts and on caster changes. Keep a guard inside its atlas rect. Include its own traversal and refresh cost in every comparison. On first use and after a teleport it must be ready before shading. Without a valid fallback stay on conventional shadows.
3. **Allocate a bounded batch.** Protect currently requested valid pages. Assign free slots first, then cold slots. Remove the old mapping before reuse. If demand exceeds capacity, increase the target pitch with hysteresis instead of cycling visible pages through the atlas. Separate a hard invalidation (a caster moved or disappeared) from a request for finer detail (an intact coarse shadow is still safe to use until replaced).
4. **Select casters.** Build a small hierarchy of dirty tile bits per level. Reject cells and roots with no projected overlap, including borders. Include off-camera casters along the entire light ray. Use the existing [meshlet shadow view](../../src/scene/meshlet/meshlet-shadow-view.js) and [DAG cut](../../src/scene/meshlet/shaders/meshlet-cut-wgsl.js) as the reference. Preserve DAG dependencies across page boundaries. Filter the selected cut against dirty tiles before emitting page-specific records. Avoid dropping an ancestor needed by a neighbouring replacement group.
5. **Rasterise and publish.** Load the persistent depth atlas, clear only selected tiles with an instanced depth draw, then rasterise caster batches. Publish completed pages after all contributing worlds have drawn. Any incomplete root coverage or record/index overflow invalidates the affected pages. Keep a per-batch failure flag initially if page-specific attribution is too expensive. An empty but fully evaluated page is valid. Never publish a truncated shadow.
6. **Sample during forward lighting.** Choose the level with the same view-depth rule as marking. Apply pitch-scaled normal offset before address resolution, then walk to a valid coarser entry or the fallback. Keep the comparison depth transform consistent with the selected map. Remap into the guarded interior and use physical atlas texel spacing for PCF. The [directional shader](../../src/scene/shader-lib/wgsl/chunks/lit/frag/lighting/lightFunctionShadow.js) needs a virtual path shared by standard and meshlet receivers. Reuse the sun shadow binding. Check one additional integer page-table texture against the fully textured shader variant and device limits.
7. **After opaque phase 2, mark next frame's receivers.** Reconstruct world position from the final opaque depth and the inverse of the actual jittered view-projection. Match render scale, origin, viewport and depth conventions. Skip sky and out-of-range pixels. Include neighbours when the maximum normal offset can cross an edge. Write requests on GPU and swap request buffers next frame. No CPU readback on the critical path. The [phase-1 depth pyramid](architecture.md#two-phase-occlusion) misses newly visible phase-2 receivers. The existing depth prepass also omits meshlets. A dedicated full prepass would duplicate geometry work and should be justified by measured fallback coverage.

### Where the performance risk lies

**Traversal.** Eight independent shadow views would consume the default eight-view allowance for one sun. Even empty indirect work can incur full claim-plane clears in [MeshletCuller](../../src/scene/meshlet/meshlet-culler.js). Start with a shared scratch view per world and schedule one or two dirty levels per frame, oldest waiting level first with a near-field preference. Use GPU-generated active-level descriptors and dispatch sizes. Serialize scratch reuse, give each dispatch its own uniform state, and keep outputs alive through rasterisation. Compare with one combined traversal using the finest overlapping dirty pitch only if repeated traversal dominates. Watch for distant casters refined by one nearby tile.

**Geometry amplification.** One selected meshlet may intersect many dirty pages. For each overlapping tile, emit a draw record containing a tile reference and reuse the current packed index convention. With 32-bit indices, a million triangles cost 11.44 MiB of index writes per copy. Tripling the copies adds 22.89 MiB per frame before vertex reads or rasterisation. Count emitted triangles divided by unique selected triangles. Cap emitted indices and records separately from tile count. Reserve camera capacity first. Coarsen or defer pages on overflow.

**Tile isolation.** [WebGPU indexed indirect arguments](https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-drawindexedindirect) cannot set a different scissor per record. Project vertices into the physical tile and clip against four tile edges with [WGSL clip distances](https://www.w3.org/TR/WGSL/#builtin-values-clip_distances) where the device exposes `supportsClipDistances`. Gate this prototype on that feature. A portable alternative is a fixed batch of scratch viewports with per-tile scissors and indirect draws followed by a depth transfer into the cache. Measure the transfer and command cost before extending support. Fragment rejection alone can rasterise a large triangle across unrelated tiles.

**Streaming and stability.** Cached shadow depth survives geometry page eviction. A reused geometry slot cannot serve as a persistent caster identity. Record dependencies by resource, instance and logical missing page for refinements that stopped on absent data. Start with a bounded reverse list and invalidate conservatively on overflow. On arrival, enqueue only affected tiles. Do not churn the cache on every install or pressure change. Use stable per-level LOD thresholds and test silhouettes across independently refreshed neighbours. Invalidate both old and new projected bounds on a transform, visibility or cast flag change. Reset on world replacement without a verified identity mapping, device loss, light rotation or removal. Add masked foliage only once alpha mip changes have a defined invalidation policy.

## Decision gates

1. **Measure demand first.** Keep cascades drawing. Add a diagnostic pass after opaque phase 2 that simulates requests, allocation and reuse. Capture unique tiles, newly requested tiles, coverage by level, missing receiver pixels, reuse distance and timing. Compare 192 and 512 fine slots, 32 and 64 updates/frame, and both pitch targets. If most pixels use fallback while moving, solve demand before adding caster rasterisation.
2. **Count casters before writing indices.** Estimate per-tile triangle amplification and dirty-level traversal work. Compare against the current cuts. Stop if traversal alone consumes the observed shadow budget. Verify that a settled view needs zero caster work and that camera geometry remains within its budget.
3. **Evaluate quality and cost together.** Compare default cascades, cascades with distribution 0.9 (first split about 40.9 m and 7.8 cm/texel), and the paged variant. Use matched poses and fixed render resolution. Run alternating trials with normal pass grouping and detailed timing separately. Report median GPU frame time, p95/p99, total memory, fallback pixel fraction and recovery frames after cuts. Test Caldera forward, mountain and jump routes, Zorah's settled hero view and teleports, then Jungle after masked support. Include a constrained geometry pool and a forced page overflow.
4. **Check correctness before expanding scope.** Use a reference depth render at the same pitch and caster LOD. Check page edges, negative coordinates, wraparound, low sun, disocclusions, camera cuts, streamed replacements and overlapping worlds. Track stale shadows, light leaks and tile cross-writes separately from acceptable coarse fallback. Keep ordinary shadows available until the prototype wins on detail or memory at an agreed frame cost.
