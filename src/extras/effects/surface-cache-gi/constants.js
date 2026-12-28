// The number of 32 bit words of a BVH node, a triangle, an instance, a material and an emissive
// triangle, as laid out in the storage buffers of SurfaceCacheWorld.
export const SC_NODE_WORDS = 16;
export const SC_TRIANGLE_WORDS = 12;
export const SC_INSTANCE_WORDS = 16;
export const SC_MATERIAL_WORDS = 16;
export const SC_EMISSIVE_WORDS = 16;

// The flag of a BVH child reference which is a leaf. Bits 28-30 then hold the number of primitives
// less one, and bits 0-27 the first primitive. The reference of an inner node is its index.
export const SC_LEAF = 0x80000000;

// The reference of a missing child of a wide BVH node.
export const SC_EMPTY = 0xffffffff;

// The number of 32 bit words of a leaf of the top level: the instance, the node of its mesh to start at,
// and the offsets of the nodes and the triangles of the mesh.
export const SC_ENTRY_WORDS = 4;

// The number of 32 bit words of the same leaf in the world buffer, with the transform of the instance.
export const SC_LEAF_WORDS = 16;

// The parts the top level splits each instance to, on average, as far as there are no more than SC_MAX_PARTS in
// total. Large scenes get fewer, but at least SC_MIN_INSTANCE_PARTS.
export const SC_INSTANCE_PARTS = 8;
export const SC_MIN_INSTANCE_PARTS = 2;
export const SC_MAX_PARTS = 16384;

// The most instances of which the hierarchy over them is rebuilt right away when some come or go. That of more is
// built over a number of frames.
export const SC_MAX_INSTANT = 2048;

// The number of 32 bit words of meshes to keep in memory, of which those not in use make room for others.
export const SC_MESH_WORDS = 2 ** 25;

// The entries of the traversal stack, which the top and the bottom level share. Hardly any ray needs more, those
// which do skip a part of the scene. More memory for each thread leaves room for fewer groups on the GPU.
export const SC_STACK = 32;

// The most triangles in a leaf.
export const SC_LEAF_TRIANGLES = 2;

// The size of the layers of the material pool, in texels.
export const SC_MATERIAL_SIZE = 128;

// The flags of a material.
export const SC_MATERIAL_TWO_SIDED = 1;
export const SC_MATERIAL_ALBEDO_MAP = 2;
export const SC_MATERIAL_EMISSIVE_MAP = 4;
// the triangles hold the colors instead of texture coordinates, see MeshletLightingProxy
export const SC_MATERIAL_BAKED = 8;

// The number of 32 bit words of a node of the hierarchy over the emissive triangles.
export const SC_LIGHT_NODE_WORDS = 16;

// The emissive triangles whose surroundings are probed each frame, a multiple of the workgroup size, and
// the rays from each.
export const SC_PROBED_TRIANGLES = 2048;
export const SC_PROBE_RAYS = 32;

// The most emissive triangles sampled explicitly. The light of the others is only found by the rays
// which happen to hit them.
export const SC_MAX_EMISSIVE = 65536;

// The part of a large scene which has to come, go or change its shape at once for the light to follow it, and for how
// many frames it is then accumulated over how many. A camera which walks changes less than 0.01.
export const SC_CHANGED_PART = 0.02;
export const SC_CHANGED_FRAMES = 40;
export const SC_CHANGED_HISTORY = 16;

// The most changes of surfaces, and as many of lights, the patches are told about in a frame. More are put together.
export const SC_MAX_CHANGES = 16;

// The kinds of changes: a surface, a light which changes little by little, and one which was turned on or off.
export const SC_CHANGE_SURFACE = 0;
export const SC_CHANGE_LIGHT = 1;
export const SC_CHANGE_SWITCH = 2;

// The frames the patches start over for after a light was turned on or off. Each takes what they bounced of its light to
// the next patch, so little of it is left after as many bounces.
export const SC_SWITCH_FRAMES = 10;

// The part of the light of the sky and the directional lights which has to change at once for them to do so.
export const SC_SWITCHED_PART = 0.2;

// The part of the scene around the camera which has to move, come or go at once for it to not count as still.
export const SC_MOVED_PART = 0.25;

// The history of the patches the camera does not see, at most.
export const SC_UNSEEN_HISTORY = 16;

// The frames after which a scene without any changes counts as still. By then the light has followed the last one. And
// how many times longer the history gets while it is.
export const SC_STILL_FRAMES = 120;
export const SC_STILL_HISTORY = 8;

// The frames patches stay without being in demand while the scene is still, at most. The light of a room comes from many
// surfaces the rays rarely hit. Would their patches leave in between, each would start over with noise.
export const SC_STILL_AGE = 3600;

// The most lights. Directional lights are sampled where the rays hit, the others by light rays.
export const SC_MAX_DIRECTIONAL = 4;
export const SC_MAX_PUNCTUAL = 32;

// The light rays traced each frame, shared by the punctual lights.
export const SC_LIGHT_RAYS = 1024;

// The rays traced each frame from the camera to all sides, for the light there to be known before the camera turns.
export const SC_AROUND_RAYS = 256;

// The number of directions the normals are discretized to, a 4x4 octahedral map.
export const SC_ANGLES = 16;

// The most cascades.
export const SC_MAX_CASCADES = 8;

// The number of 32 bit words of a patch, see ScPatch in surface-cache-common-wgsl.js.
export const SC_PATCH_WORDS = 48;

// The slots of the patch ring each defragmentation workgroup sorts.
export const SC_DEFRAG_WINDOW = 1024;

// The debug views.
export const SC_DEBUG_NONE = 0;
export const SC_DEBUG_PATCHES = 1;
export const SC_DEBUG_IRRADIANCE = 2;
export const SC_DEBUG_SCREEN = 3;
export const SC_DEBUG_ALBEDO = 4;
export const SC_DEBUG_CASCADES = 5;
export const SC_DEBUG_HISTORY = 6;
