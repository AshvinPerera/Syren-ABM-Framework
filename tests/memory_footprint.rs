//! Heap footprint of small archetypes.
//!
//! This binary installs a counting global allocator, so it measures only its
//! own allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, RwLock};

use syren::{advanced::EntityShards, Bundle, Command, ComponentRegistry, ECSManager};

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

// SAFETY: forwards to the system allocator and only counts sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(
            new_size as isize - layout.size() as isize,
            Ordering::Relaxed,
        );
        // SAFETY: forwarded unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

macro_rules! columns {
    ($($name:ident),*) => { $( #[derive(Clone, Copy)] #[allow(dead_code)] struct $name([u64; 8]); )* };
}
columns!(C0, C1, C2, C3, C4, C5, C6, C7);

#[test]
fn sixty_single_entity_archetypes_stay_small() {
    let registry = Arc::new(RwLock::new(ComponentRegistry::new()));
    let ids = {
        let mut r = registry.write().unwrap();
        let ids = [
            r.register::<C0>().unwrap(),
            r.register::<C1>().unwrap(),
            r.register::<C2>().unwrap(),
            r.register::<C3>().unwrap(),
            r.register::<C4>().unwrap(),
            r.register::<C5>().unwrap(),
            r.register::<C6>().unwrap(),
            r.register::<C7>().unwrap(),
        ];
        r.freeze();
        ids
    };
    let ecs = ECSManager::with_registry(EntityShards::new(1).unwrap(), registry);
    let before = LIVE.load(Ordering::Relaxed);
    let world = ecs.world_ref();
    // 60 distinct archetypes, each with four to eight 64-byte columns.
    let mut made = 0;
    for mask in (1u32..256).rev() {
        if mask.count_ones() < 4 || made == 60 {
            continue;
        }
        let mut bundle = Bundle::new();
        for (bit, &id) in ids.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                match bit {
                    0 => bundle.insert(id, C0([0; 8])),
                    1 => bundle.insert(id, C1([0; 8])),
                    2 => bundle.insert(id, C2([0; 8])),
                    3 => bundle.insert(id, C3([0; 8])),
                    4 => bundle.insert(id, C4([0; 8])),
                    5 => bundle.insert(id, C5([0; 8])),
                    6 => bundle.insert(id, C6([0; 8])),
                    _ => bundle.insert(id, C7([0; 8])),
                }
            }
        }
        world.defer(Command::Spawn { bundle }).unwrap();
        made += 1;
    }
    assert_eq!(made, 60);
    ecs.apply_deferred_commands().unwrap();
    let used = LIVE.load(Ordering::Relaxed) - before;
    assert!(used < 10 << 20, "used {used} bytes");
}
