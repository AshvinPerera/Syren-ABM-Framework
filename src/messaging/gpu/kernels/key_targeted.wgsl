
// The recipient without the bits that are zero in every entity of the world, in
// the order of the raw recipients.
fn key_of(word: u32, position: u32) -> u32 {
    let low = source[word + p.word0];
    let version = source[word + p.word1];
    let index = low & ((1u << INDEX_BITS) - 1u);
    let shard = low >> INDEX_BITS;
    if (index >= p.index_count || shard >= p.shard_count || version > p.max_version) {
        atomicStore(&control[SYREN_NEEDS_CPU], 1u);
        return p.key_count;
    }
    return (((version << p.shard_bits) | shard) << p.index_bits) | index;
}
