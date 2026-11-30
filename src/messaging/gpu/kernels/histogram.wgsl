// Counts the digits of each tile of 256 keys.
struct Params { len: u32, tiles: u32, shift: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> histogram: array<u32>;

var<workgroup> counts: array<atomic<u32>, RADIX>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let i = tile.x * 256u + local;
    if (i < p.len) {
        atomicAdd(&counts[(keys[i] >> p.shift) & (RADIX - 1u)], 1u);
    }
    workgroupBarrier();
    if (local < RADIX) {
        histogram[local * p.tiles + tile.x] = atomicLoad(&counts[local]);
    }
}
