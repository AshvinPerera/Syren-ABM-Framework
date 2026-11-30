// Replaces each number of a block of 256 by the sum of those before it, plus the
// block's entry of `bases` unless there is only one block.
struct Params { len: u32, only_block: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> bases: array<u32>;
@group(0) @binding(2) var<storage, read_write> numbers: array<u32>;

var<workgroup> sums: array<array<u32, 256>, 2>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) block: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let i = block.x * 256u + local;
    var first = 0u;
    if (local > 0u && i - 1u < p.len) {
        first = numbers[i - 1u];
    }
    sums[0][local] = first;
    workgroupBarrier();
    var from_row = 0u;
    for (var distance = 1u; distance < 256u; distance = distance * 2u) {
        var value = sums[from_row][local];
        if (local >= distance) {
            value = value + sums[from_row][local - distance];
        }
        sums[1u - from_row][local] = value;
        workgroupBarrier();
        from_row = 1u - from_row;
    }
    var base = 0u;
    if (p.only_block == 0u) {
        base = bases[block.x];
    }
    if (i < p.len) {
        numbers[i] = base + sums[from_row][local];
    }
}
