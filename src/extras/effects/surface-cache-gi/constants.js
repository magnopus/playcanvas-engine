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

// The parts the top level splits each instance to, on average, and the most of them all.
export const SC_INSTANCE_PARTS = 8;
export const SC_MAX_PARTS = 16384;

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

// The number of 32 bit words of a node of the hierarchy over the emissive triangles.
export const SC_LIGHT_NODE_WORDS = 16;

// The emissive triangles whose surroundings are probed each frame, a multiple of the workgroup size, and
// the rays from each.
export const SC_PROBED_TRIANGLES = 2048;
export const SC_PROBE_RAYS = 32;

// The most emissive triangles sampled explicitly. The light of the others is only found by the rays
// which happen to hit them.
export const SC_MAX_EMISSIVE = 65536;

// The most lights. Directional lights are sampled where the rays hit, the others by light rays.
export const SC_MAX_DIRECTIONAL = 4;
export const SC_MAX_PUNCTUAL = 32;

// The light rays traced each frame, shared by the punctual lights.
export const SC_LIGHT_RAYS = 1024;

// The number of directions the normals are discretized to, a 4x4 octahedral map.
export const SC_ANGLES = 16;

// The most cascades.
export const SC_MAX_CASCADES = 8;

// The number of 32 bit words of a patch, see ScPatch in surface-cache-common-wgsl.js.
export const SC_PATCH_WORDS = 36;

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
