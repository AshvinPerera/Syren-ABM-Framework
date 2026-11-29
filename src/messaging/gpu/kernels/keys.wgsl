// Finds the sort key of each message of one segment: a stretch of CPU messages,
// or of slots that a GPU system could fill.
struct Params {
    first: u32,          // position of the segment among all messages and slots
    len: u32,
    source_base: u32,    // index of the segment's first message in `source`
    value_base: u32,     // added to that index in `vals`
    flag_mode: u32,      // 0: all filled, 1: by `flags`, 2: below the append counter
    item_words: u32,
    key_count: u32,      // also the key of a slot that is not filled
    word0: u32,          // words of the key in a message
    word1: u32,
    columns: u32,
    rows: u32,
    index_bits: u32,
    shard_bits: u32,
    index_count: u32,
    shard_count: u32,
    max_version: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read> edges: array<u32>;
@group(0) @binding(4) var<storage, read_write> keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> vals: array<u32>;
@group(0) @binding(6) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> control: array<atomic<u32>>;

var<workgroup> filled_here: atomic<u32>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    if (id.x < p.len) {
        let item = p.source_base + id.x;
        let position = p.first + id.x;
        var filled = true;
        if (p.flag_mode == 1u) {
            filled = flags[item] != 0u;
        } else if (p.flag_mode == 2u) {
            filled = item < atomicLoad(&control[SYREN_APPEND_COUNTER]);
        }
        var key = p.key_count;
        if (filled) {
            atomicAdd(&filled_here, 1u);
            key = key_of(item * p.item_words, position);
        }
        keys[position] = key;
        vals[position] = p.value_base + item;
    }
    workgroupBarrier();
    if (local == 0u) {
        atomicAdd(&control[SYREN_FINAL_COUNT], atomicLoad(&filled_here));
    }
}
