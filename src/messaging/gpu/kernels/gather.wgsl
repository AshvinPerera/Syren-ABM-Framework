// Copies the messages in the order of the sorted keys.
struct Params { len: u32, cpu_count: u32, item_words: u32, key_count: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cpu: array<u32>;
@group(0) @binding(2) var<storage, read> slots: array<u32>;
@group(0) @binding(3) var<storage, read> keys: array<u32>;
@group(0) @binding(4) var<storage, read> vals: array<u32>;
@group(0) @binding(5) var<storage, read_write> sorted: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.len || keys[id.x] >= p.key_count) {
        return;
    }
    let item = vals[id.x];
    let place = id.x * p.item_words;
    if (item < p.cpu_count) {
        let word = item * p.item_words;
        for (var w = 0u; w < p.item_words; w = w + 1u) {
            sorted[place + w] = cpu[word + w];
        }
    } else {
        let word = (item - p.cpu_count) * p.item_words;
        for (var w = 0u; w < p.item_words; w = w + 1u) {
            sorted[place + w] = slots[word + w];
        }
    }
}
