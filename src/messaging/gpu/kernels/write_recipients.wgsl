// Writes the row (low word, high word, start, end) of each recipient. `rows[i]`
// is the number of recipients whose first message is before message `i`.
struct Params {
    len: u32,
    key_count: u32,
    index_bits: u32,
    shard_bits: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> rows: array<u32>;
@group(0) @binding(3) var<storage, read_write> index: array<u32>;
@group(0) @binding(4) var<storage, read_write> control: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p.len || keys[i] >= p.key_count) {
        return;
    }
    let key = keys[i];
    let is_first = i == 0u || keys[i - 1u] != key;
    let row = rows[i] + select(0u, 1u, is_first) - 1u;
    if (is_first) {
        let slot = key & ((1u << p.index_bits) - 1u);
        let shard = (key >> p.index_bits) & ((1u << p.shard_bits) - 1u);
        index[row * 4u] = (shard << INDEX_BITS) | slot;
        index[row * 4u + 1u] = key >> (p.index_bits + p.shard_bits);
        index[row * 4u + 2u] = i;
    }
    var next = p.key_count;
    if (i + 1u < p.len) {
        next = keys[i + 1u];
    }
    if (next != key) {
        index[row * 4u + 3u] = i + 1u;
    }
    if (next >= p.key_count) {
        control[SYREN_INDEX_WORDS] = (row + 1u) * 4u;
    }
}
