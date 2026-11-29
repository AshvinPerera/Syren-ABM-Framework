// Marks the first message of each recipient.
struct Params { len: u32, key_count: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> marks: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p.len) {
        return;
    }
    let is_first = keys[i] < p.key_count && (i == 0u || keys[i - 1u] != keys[i]);
    marks[i] = select(0u, 1u, is_first);
}
