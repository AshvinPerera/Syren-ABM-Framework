// Moves keys and values to their places by one digit. Within a tile, the keys
// with one digit keep their order.
struct Params { len: u32, tiles: u32, shift: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> vals: array<u32>;
@group(0) @binding(3) var<storage, read> starts: array<u32>;
@group(0) @binding(4) var<storage, read_write> sorted_keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> sorted_vals: array<u32>;

// Bit `l` of the 256 bits of a digit: invocation `l` has that digit.
var<workgroup> members: array<atomic<u32>, RADIX * 8u>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let i = tile.x * 256u + local;
    let word = local / 32u;
    let bit = 1u << (local % 32u);
    var key = 0u;
    var digit = 0u;
    if (i < p.len) {
        key = keys[i];
        digit = (key >> p.shift) & (RADIX - 1u);
        atomicOr(&members[digit * 8u + word], bit);
    }
    workgroupBarrier();
    if (i < p.len) {
        var before = countOneBits(atomicLoad(&members[digit * 8u + word]) & (bit - 1u));
        for (var w = 0u; w < word; w = w + 1u) {
            before = before + countOneBits(atomicLoad(&members[digit * 8u + w]));
        }
        let place = starts[digit * p.tiles + tile.x] + before;
        sorted_keys[place] = key;
        sorted_vals[place] = vals[i];
    }
}
