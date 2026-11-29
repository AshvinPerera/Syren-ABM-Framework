//! Layout of the control words and of message keys.

use crate::messaging::error::MessagingError;
use crate::messaging::registry::Specialisation;

use super::GpuTargetKeyLayout;

/// Declares the control words, for Rust and for WGSL.
macro_rules! control_words {
    ($($(#[$doc:meta])* $name:ident = $index:literal;)+) => {
        $($(#[$doc])* pub(super) const $name: usize = $index;)+

        /// WGSL constants for the words of the control buffer of a message type.
        ///
        /// | Word | Content |
        /// |---|---|
        /// | `SYREN_ITEM_SIZE` | size of a message in bytes |
        /// | `SYREN_CAPACITY` | number of slots |
        /// | `SYREN_FINAL_COUNT` | number of messages to read |
        /// | `SYREN_INDEX_WORDS` | number of words of the index |
        /// | `SYREN_OVERFLOW` | a shader sets it to 1 if it has no slot for a message; the tick then fails |
        /// | `SYREN_APPEND_COUNTER` | number of slots taken by appending |
        ///
        /// The other words belong to the engine.
        pub const WGSL_MESSAGE_CONTROL: &str = concat!(
            $("const SYREN_", stringify!($name), ": u32 = ", $index, "u;\n"),+
        );
    };
}

control_words! {
    /// Size of a message in bytes.
    ITEM_SIZE = 0;
    /// Number of slots.
    CAPACITY = 1;
    /// Number of finalised messages.
    FINAL_COUNT = 2;
    /// Number of words of the index.
    INDEX_WORDS = 3;
    /// Nonzero if a shader had no slot for a message.
    OVERFLOW = 4;
    /// Number of slots taken by appending.
    APPEND_COUNTER = 5;
    /// Position of the first message with an invalid key.
    FIRST_INVALID = 6;
    /// Nonzero if the kernels cannot represent a key.
    NEEDS_CPU = 7;
}

/// Number of control words.
pub(super) const CONTROL_WORDS: usize = 8;
/// Size of the control buffer.
pub(super) const CONTROL_BYTES: u64 = (CONTROL_WORDS * 4) as u64;
/// Value of [`FIRST_INVALID`] if every key is valid.
pub(super) const NONE_INVALID: u32 = u32::MAX;

/// WGSL function `syren_append_slot` that takes a slot for a message, for shaders
/// that contain [`WGSL_MESSAGE_CONTROL`] and whose control buffer is called
/// `control`. It returns `0xffffffff` if there is none, and the tick fails.
pub const WGSL_APPEND_SLOT: &str = r#"
fn syren_append_slot() -> u32 {
    let slot = atomicAdd(&control[SYREN_APPEND_COUNTER], 1u);
    if (slot >= atomicLoad(&control[SYREN_CAPACITY])) {
        atomicStore(&control[SYREN_OVERFLOW], 1u);
        return 0xffffffffu;
    }
    return slot;
}
"#;

/// Where the key of a message is, in 32-bit words from its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuKeyMetadata {
    /// Unknown to the GPU, or there is none.
    None,
    Bucket {
        key_word_offset: u32,
    },
    Spatial {
        x_word_offset: u32,
        y_word_offset: u32,
    },
    Targeted {
        layout: GpuTargetKeyLayout,
    },
}

impl GpuKeyMetadata {
    /// Words of the key: the bucket, `x` and `y`, or the low and the high word of
    /// the recipient. `None` if the GPU cannot find the key of `specialisation`.
    pub(super) fn words(self, specialisation: Specialisation) -> Option<[u32; 2]> {
        match (specialisation, self) {
            (Specialisation::BruteForce, _) => Some([0, 0]),
            (Specialisation::Bucket { .. }, Self::Bucket { key_word_offset }) => {
                Some([key_word_offset; 2])
            }
            (
                Specialisation::Spatial(_),
                Self::Spatial {
                    x_word_offset,
                    y_word_offset,
                },
            ) => Some([x_word_offset, y_word_offset]),
            (Specialisation::Targeted, Self::Targeted { layout }) => Some(match layout {
                GpuTargetKeyLayout::U64Word { word_offset } => {
                    [word_offset, word_offset.saturating_add(1)]
                }
                GpuTargetKeyLayout::U32Pair {
                    low_word_offset,
                    high_word_offset,
                } => [low_word_offset, high_word_offset],
            }),
            _ => None,
        }
    }
}

/// Checks the size of a message and the place of its key.
pub(super) fn validate(
    type_name: &'static str,
    item_size: usize,
    specialisation: Specialisation,
    key: GpuKeyMetadata,
) -> Result<(), MessagingError> {
    let invalid = |reason: &str| {
        Err(MessagingError::InvalidGpuMessageLayout {
            type_name,
            reason: reason.to_owned(),
        })
    };
    if !item_size.is_multiple_of(4) {
        return invalid("the size of a GPU message is a multiple of 4");
    }
    if key == GpuKeyMetadata::None {
        return Ok(());
    }
    match key.words(specialisation) {
        None => invalid("the key metadata is of another kind of message"),
        Some(words) if words.iter().any(|&w| w as usize >= item_size / 4) => {
            invalid("the key is outside the message")
        }
        Some(_) => Ok(()),
    }
}
