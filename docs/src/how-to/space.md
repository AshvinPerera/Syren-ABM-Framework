# Use grids and continuous space

_Requires the `environment` feature (implied by `model`)._

The space layer indexes agents by position so systems can find neighbours. There
are two spaces, both built from a [`GridGeometry`] (extent, cell size, and whether
edges wrap):

- [`GridSpace2D`] — a discrete grid of cells.
- [`ContinuousSpace2D`] — a continuous 2-D plane or torus, indexed by a cell grid.

A space is rebuilt every tick from positions that a system *stages*. Systems that
query it observe the snapshot built at the boundary after the staging system. The
space's channel orders them: the staging system produces it, querying systems
consume it.

## Continuous space

Register the space on the model. The handle provides the staging system for a
position component that implements [`SpacePosition`], and the typed id with which
systems access the space:

```rust
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# use std::sync::{Arc, RwLock};
use syren::agents::AgentTemplate;
use syren::model::ModelBuilder;
use syren::space::{GridGeometry, SpacePosition};
use syren::{AccessSets, ComponentRegistry, FnSystem};

#[derive(Clone, Copy, Default)]
struct Bird {
    x: f32,
    y: f32,
    neighbours: u32,
}

impl SpacePosition for Bird {
    fn xy(&self) -> (f32, f32) {
        (self.x, self.y)
    }
}

let mut registry = ComponentRegistry::new();
let bird = registry.register::<Bird>()?;
# let registry = Arc::new(RwLock::new(registry));
let mut builder = ModelBuilder::new().with_component_registry(registry);

// A 100 x 100 torus with cells of 5 x 5.
let sky = builder.register_continuous_space(GridGeometry::new(100.0, 100.0, 5.0, true)?)?;

let mut access = AccessSets::default();
access.write.set(bird);
access.consumes.insert(sky.channel());

# let flock: Vec<Bird> = (0..100).map(|i| Bird { x: i as f32, ..Bird::default() }).collect();
let mut model = builder
    .with_agent_template(AgentTemplate::builder("bird").with_component::<Bird>(bird)?.build())?
    .with_agent_population("bird", bird, flock)?
    .with_system(sky.reindex_system::<Bird>(1, bird))
    .with_system(FnSystem::new(2, "count neighbours", access, move |ecs| {
        let sky = ecs.boundary_resource(sky.boundary())?;
        let query = ecs.query()?.write::<Bird>()?.build()?;
        ecs.for_each_entity_w1::<Bird>(query, |entity, bird| {
            bird.neighbours = sky
                .neighbors_within(bird.x, bird.y, 3.0)
                .filter(|(other, _position)| *other != entity)
                .count() as u32;
        })
    }))
    .build()?;
model.tick()?;
# let query = model.ecs().world_ref().query()?.read::<Bird>()?.build()?;
# model.ecs().world_ref().for_each_r1::<Bird>(query, |bird| assert_eq!(bird.neighbours, 6))?;
# Ok(())
# }
```

`neighbors_within` tests the exact distance, the shortest way around on a torus.
`nearest_k` collects the `k` nearest agents. An agent that is staged twice is
counted twice by both.

## Discrete grid

Register a grid with `builder.register_grid_space(GridGeometry::cells(cols, rows,
torus)?)`. Its position component implements [`GridPosition`]. Systems then use:

```rust,ignore
let here = grid.occupants(col, row);              // entities in a cell
let neighbours = grid.moore_neighborhood(col, row, radius);
let adjacent = grid.von_neumann_neighborhood(col, row, radius);
```

A neighbourhood visits every cell once and leaves out the centre, also when the
radius is larger than the grid.

## Movement claims

Where several agents compete for a cell, use [`GridClaims`]. In a first system every
agent bids for a cell; in a second system the agents that won move. The lowest
entity id wins a cell, whatever the order of the bids.

```rust,ignore
// bidding system: produces space.claims_channel()
grid.claims().bid(col, row, entity);
// resolving system: consumes space.claims_channel()
if grid.claims().won(col, row, entity) { /* move */ }
```

The claims channel makes the scheduler run the resolving system in a later stage
than every bidding system. Claims are cleared at the start of each tick.

## Positions outside the space

| Input | Torus | Plane |
|---|---|---|
| staged position | wrapped; non-finite becomes 0 | moved to the nearest edge; NaN becomes 0 |
| query point | wrapped | used as it is |
| staged cell | wrapped | moved to the nearest edge cell |
| queried or claimed cell | wrapped | no such cell |

Staging a NaN coordinate is an assertion failure in debug builds. A negative or NaN
radius finds nothing.

On a torus the cells are stretched to fill the extent exactly: a torus of width 95
with cell size 10 has ten cells of width 9.5. On a plane the last cell reaches beyond
the extent instead. The cell size affects performance and the order of results, not
which agents a query finds.

[`GridGeometry`]: https://docs.rs/syren/latest/syren/space/struct.GridGeometry.html
[`GridSpace2D`]: https://docs.rs/syren/latest/syren/space/struct.GridSpace2D.html
[`ContinuousSpace2D`]: https://docs.rs/syren/latest/syren/space/struct.ContinuousSpace2D.html
[`GridClaims`]: https://docs.rs/syren/latest/syren/space/struct.GridClaims.html
[`SpacePosition`]: https://docs.rs/syren/latest/syren/space/trait.SpacePosition.html
[`GridPosition`]: https://docs.rs/syren/latest/syren/space/trait.GridPosition.html
