
// Cell of a coordinate given by its bits. `edges[first + c]` holds the bits of
// the smallest coordinate of cell `c`. Comparing bits orders non-negative
// numbers and is exact; negative and NaN coordinates are in cell 0.
fn cell_of(bits: u32, first: u32, count: u32) -> u32 {
    if (bits > 0x7f800000u) {
        return 0u;
    }
    var low = 0u;
    var high = count;
    while (high - low > 1u) {
        let middle = (low + high) / 2u;
        if (bits >= edges[first + middle]) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return low;
}

fn key_of(word: u32, position: u32) -> u32 {
    let column = cell_of(source[word + p.word0], 0u, p.columns);
    let row = cell_of(source[word + p.word1], p.columns, p.rows);
    let key = row * p.columns + column;
    atomicAdd(&counts[key], 1u);
    return key;
}
