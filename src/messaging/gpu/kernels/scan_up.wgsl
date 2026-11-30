// Sums blocks of 256 numbers.
struct Params { len: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> numbers: array<u32>;
@group(0) @binding(2) var<storage, read_write> sums: array<u32>;

var<workgroup> sum: atomic<u32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) block: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let i = block.x * 256u + local;
    if (i < p.len) {
        atomicAdd(&sum, numbers[i]);
    }
    workgroupBarrier();
    if (local == 0u) {
        sums[block.x] = atomicLoad(&sum);
    }
}
