// main shader entry point for the lit material for other render passes
export default /* wgsl */`

#ifdef PICK_PASS
    #include "pickPS"
#endif

#ifdef PREPASS_PASS
    #include "floatAsUintPS"
#endif

#if defined(MOTION_PASS) && defined(LIT_MSDF)
    #include "gammaPS"
    #include "msdfPS"
#endif

@fragment
fn fragmentMain(input: FragmentInput) -> FragmentOutput {

    #include "litEngineMainStartPS"

    #ifdef CLIP_PLANES
        applyClipPlanes(vPositionW);
    #endif

    #include "litUserMainStartPS"

    var output: FragmentOutput;
    
    evaluateFrontend();

    #ifdef PICK_PASS
        output.color = getPickOutput();
        #ifdef DEPTH_PICK_PASS
            output.color1 = getPickDepth();
        #endif
        #ifdef NORMAL_PICK_PASS
            // world-space interpolated vertex normal. The normal-pick pass forces needsNormal,
            // so the NORMALS varying (vNormalW) is always generated. getPickNormal normalizes,
            // so the raw interpolated value is fine. Note: this is the geometric surface normal,
            // not the normal-mapped one - sufficient for pick-point orientation.
            output.color2 = getPickNormal(vNormalW);
        #endif
    #endif

    #ifdef PREPASS_PASS
        output.color = float2vec4(vLinearDepth);
    #endif

    #ifdef MOTION_PASS
        // a blended surface owns the motion only where it is mostly opaque, elsewhere what shows
        // through it keeps its own
        #if LIT_BLEND_TYPE != NONE
            var coverage = litArgs_opacity;
            #ifdef LIT_MSDF
                coverage = applyMsdf(vec4f(coverage)).a;
            #endif
            if (coverage < 0.5) {
                discard;
            }
        #endif

        // the offset to the previous position in normalized device coordinates, and the linear depth
        output.color = vec4f(vMotionPrevious.xy / vMotionPrevious.w - vMotionCurrent.xy / vMotionCurrent.w, vMotionCurrent.w, 1.0);
    #endif

    #include "litEngineMainEndPS"
    #include "litUserMainEndPS"

    return output;
}
`;
