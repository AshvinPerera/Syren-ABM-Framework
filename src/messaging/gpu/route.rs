//! Choice of where a channel is finalised.

use crate::engine::boundary::BoundaryChannelProfile;
use crate::messaging::registry::Specialisation;

/// Where the messages of a channel are finalised. The result is the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuFinalisePolicy {
    /// On the GPU from the numbers of messages on that were measured for the type of
    /// adapter: [`GpuRouteTable::DISCRETE`] or [`GpuRouteTable::INTEGRATED`].
    #[default]
    Adaptive,
    /// On the GPU from the given numbers of messages on.
    Table(GpuRouteTable),
    /// On the GPU, unless the messages exceed what the device supports, a
    /// recipient is not an entity of the world, or there is no device and no GPU
    /// system produces or consumes the messages.
    AlwaysGpu,
    /// On the CPU.
    AlwaysCpu,
}

/// Numbers of messages from which each kind of message is finalised on the GPU.
///
/// The constants come from measurements of whole ticks: from each threshold on, the
/// median tick time with finalisation on the GPU is at most 0.9 of that with
/// finalisation on the CPU. Measured were up to 1,048,576 messages of 32 and 64
/// bytes, with 64, 4,096 and 65,536 buckets or cells; GPU systems used three of
/// four message slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRouteTable {
    /// Brute-force messages.
    pub brute_force: GpuRouteThresholds,
    /// Bucketed messages.
    pub bucket: GpuRouteThresholds,
    /// Spatial messages.
    pub spatial: GpuRouteThresholds,
    /// Targeted messages.
    pub targeted: GpuRouteThresholds,
}

/// Numbers of messages (and empty slots) from which a channel is finalised on the
/// GPU; `usize::MAX` means never. A channel that no GPU system produces and a CPU
/// system consumes is always finalised on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuRouteThresholds {
    /// A GPU system produces the messages and only GPU systems consume them.
    pub gpu_to_gpu: usize,
    /// A GPU system produces the messages and a CPU system consumes them.
    pub gpu_to_cpu: usize,
    /// CPU systems produce the messages and only GPU systems consume them.
    pub cpu_to_gpu: usize,
}

/// Never finalised on the GPU.
const NEVER: usize = usize::MAX;

const fn thresholds(gpu_to_gpu: usize, gpu_to_cpu: usize, cpu_to_gpu: usize) -> GpuRouteThresholds {
    GpuRouteThresholds {
        gpu_to_gpu,
        gpu_to_cpu,
        cpu_to_gpu,
    }
}

impl GpuRouteTable {
    /// Table for discrete GPUs, measured on an RTX 4060 Laptop GPU and an i7-13700HX.
    pub const DISCRETE: Self = Self {
        brute_force: thresholds(8_192, 16_384, 1_048_576),
        bucket: thresholds(8_192, 16_384, 262_144),
        spatial: thresholds(8_192, 16_384, 262_144),
        targeted: thresholds(8_192, 32_768, 65_536),
    };

    /// Table for all other adapters, measured on the UHD Graphics 770 of an
    /// i7-13700HX.
    pub const INTEGRATED: Self = Self {
        brute_force: thresholds(131_072, NEVER, NEVER),
        bucket: thresholds(131_072, NEVER, NEVER),
        spatial: thresholds(131_072, NEVER, NEVER),
        targeted: thresholds(131_072, NEVER, NEVER),
    };

    fn thresholds(&self, specialisation: Specialisation) -> GpuRouteThresholds {
        match specialisation {
            Specialisation::BruteForce => self.brute_force,
            Specialisation::Bucket { .. } => self.bucket,
            Specialisation::Spatial(_) => self.spatial,
            Specialisation::Targeted => self.targeted,
        }
    }
}

/// Whether finalising a channel involves the GPU at all. If not, it is finalised
/// like a channel of CPU messages.
pub(crate) fn uses_gpu(policy: GpuFinalisePolicy, profile: BoundaryChannelProfile) -> bool {
    profile.gpu_producer || profile.gpu_consumer || policy == GpuFinalisePolicy::AlwaysGpu
}

/// Whether a channel of `n` messages and slots is finalised on the GPU, which is a
/// discrete one or not.
pub(super) fn prefers_gpu(
    policy: GpuFinalisePolicy,
    is_discrete: bool,
    specialisation: Specialisation,
    profile: BoundaryChannelProfile,
    n: usize,
) -> bool {
    let table = match policy {
        GpuFinalisePolicy::AlwaysCpu => return false,
        GpuFinalisePolicy::AlwaysGpu => return true,
        GpuFinalisePolicy::Table(table) => table,
        GpuFinalisePolicy::Adaptive if is_discrete => GpuRouteTable::DISCRETE,
        GpuFinalisePolicy::Adaptive => GpuRouteTable::INTEGRATED,
    };
    let thresholds = table.thresholds(specialisation);
    n >= match (profile.gpu_producer, profile.cpu_consumer) {
        (true, false) => thresholds.gpu_to_gpu,
        (true, true) => thresholds.gpu_to_cpu,
        (false, false) => thresholds.cpu_to_gpu,
        (false, true) => NEVER,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_route_depends_on_producers_consumers_and_size() {
        let profile = |gpu_producer: bool, gpu_consumer, cpu_consumer| BoundaryChannelProfile {
            channel_id: 0,
            cpu_producer: !gpu_producer,
            gpu_producer,
            cpu_consumer,
            gpu_consumer,
        };
        let adaptive = GpuFinalisePolicy::default();
        assert!(!uses_gpu(adaptive, profile(false, false, true)));
        assert!(!uses_gpu(
            GpuFinalisePolicy::AlwaysCpu,
            profile(false, false, true)
        ));
        assert!(uses_gpu(
            GpuFinalisePolicy::AlwaysGpu,
            profile(false, false, true)
        ));
        assert!(uses_gpu(adaptive, profile(false, true, false)));

        let kind = Specialisation::BruteForce;
        let table = GpuRouteTable {
            brute_force: GpuRouteThresholds {
                gpu_to_gpu: 10,
                gpu_to_cpu: 20,
                cpu_to_gpu: 30,
            },
            ..GpuRouteTable::DISCRETE
        };
        let policy = GpuFinalisePolicy::Table(table);
        for (profile, threshold) in [
            (profile(true, true, false), 10),
            (profile(true, false, false), 10),
            (profile(true, true, true), 20),
            (profile(false, true, false), 30),
            (profile(false, true, true), usize::MAX),
        ] {
            assert!(prefers_gpu(policy, true, kind, profile, threshold));
            assert!(!prefers_gpu(policy, true, kind, profile, threshold - 1));
        }
        let cpu_only = profile(false, false, true);
        assert!(prefers_gpu(
            GpuFinalisePolicy::AlwaysGpu,
            true,
            kind,
            cpu_only,
            0
        ));
        assert!(!prefers_gpu(
            GpuFinalisePolicy::AlwaysCpu,
            true,
            kind,
            profile(true, true, false),
            1 << 30
        ));
    }
}
