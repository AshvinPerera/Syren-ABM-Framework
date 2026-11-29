
fn key_of(word: u32, position: u32) -> u32 {
    let key = source[word + p.word0];
    if (key >= p.key_count) {
        atomicMin(&control[SYREN_FIRST_INVALID], position);
        return p.key_count;
    }
    atomicAdd(&counts[key], 1u);
    return key;
}
