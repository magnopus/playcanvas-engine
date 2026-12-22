// main shader entry point for the lit material for other render passes
export default /* glsl */`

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

void main(void) {

    #include "litEngineMainStartPS"

    #ifdef CLIP_PLANES
        applyClipPlanes(vPositionW);
    #endif

    #include "litUserMainStartPS"

    evaluateFrontend();

    #ifdef PICK_PASS
        pcFragColor0 = getPickOutput();
        #ifdef DEPTH_PICK_PASS
            pcFragColor1 = getPickDepth();
        #endif
        #ifdef NORMAL_PICK_PASS
            // world-space interpolated vertex normal. The normal-pick pass forces needsNormal,
            // so the NORMALS varying (vNormalW) is always generated. getPickNormal normalizes,
            // so the raw interpolated value is fine. Note: this is the geometric surface normal,
            // not the normal-mapped one - sufficient for pick-point orientation.
            pcFragColor2 = getPickNormal(vNormalW);
        #endif
    #endif

    #ifdef PREPASS_PASS
        gl_FragColor = float2vec4(vLinearDepth);
    #endif

    #ifdef MOTION_PASS
        // a blended surface owns the motion only where it is mostly opaque, elsewhere what shows
        // through it keeps its own
        #if LIT_BLEND_TYPE != NONE
            float coverage = litArgs_opacity;
            #ifdef LIT_MSDF
                coverage = applyMsdf(vec4(coverage)).a;
            #endif
            if (coverage < 0.5) {
                discard;
            }
        #endif

        // the offset to the previous position in normalized device coordinates, and the linear depth
        gl_FragColor = vec4(vMotionPrevious.xy / vMotionPrevious.w - vMotionCurrent.xy / vMotionCurrent.w, vMotionCurrent.w, 1.0);
    #endif

    #include "litEngineMainEndPS"
    #include "litUserMainEndPS"
}
`;
