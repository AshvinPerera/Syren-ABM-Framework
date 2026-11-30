# Messaging

_Requires the `messaging` feature._

Agents that influence one another do so through **messages**. A message type is
registered against a **specialisation** that decides how messages are indexed and
delivered; producers emit messages during one stage and consumers read them in a
later stage, with the message buffers acting as a boundary between them.

## The four specialisations

| Specialisation | Delivery model | Use when |
| --- | --- | --- |
| **Brute-force** | Every consumer can see every message. | The set is small, or every agent must consider every message. |
| **Bucket** | Messages are grouped into a fixed number of buckets. | Messages are addressed to one of a known set of groups (a sector, a bank). |
| **Spatial** | Messages are indexed by grid cell. | Delivery is by locality — neighbours within a cell or radius. |
| **Targeted** | Messages are addressed to a specific recipient. | Each message has a single intended recipient. |

Each specialisation is registered with the matching `ModelBuilder` method
(`register_brute_force_message`, `register_bucket_message`,
`register_spatial_message`, `register_targeted_message`), which returns a typed
[`MessageHandle`]. The handle is a small `Copy` token a system stores and uses to
emit or read that message type.

## Emitting and consuming

A system emits with the message boundary's `emit`, or takes an `emitter` for a
tight loop (it validates the handle once). Emission during a parallel stage is
staged per worker thread without locks and finalised at the stage boundary.

Messages are delivered in the order of where they were emitted: by system id,
then by the query within the system's run, then by the data block of that query,
and within a block in program order. The delivered order is therefore the same
at any thread count, and keyed specialisations keep it inside each bucket, cell
and inbox. A query issued inside another query's closure delivers at that point
of the outer block.

Tasks a system spawns itself, and queries it issues concurrently, have no
position the data defines. Give their messages an order with `emit_keyed`:
keyed messages are delivered after all other messages of their type, in
ascending key order, wherever they were emitted.

Reading a message type through the wrong specialisation's reader returns
`MessagingError::WrongSpecialisation`. A spatial query returns the messages in
the cells overlapping the query circle's bounding box; positions outside the
grid are clamped into the edge cells, and a NaN position lands in cell `(0, 0)`.

A consuming system reads the finalised messages for its handle in a later stage.
Because the message boundary owns a channel, the scheduler orders emitters before
consumers automatically.

## GPU messaging

With `messaging_gpu`, GPU systems can produce and consume messages, also together
with CPU systems. The messages of CPU systems are delivered first, then those of GPU
systems by system id, archetype and row. Large channels between GPU systems are
finalised on the device. See [add a GPU component and system](../how-to/gpu.md).

For worked examples of each specialisation, see [use each message
specialisation](../how-to/messaging.md).

[`MessageHandle`]: https://docs.rs/syren/latest/syren/messaging/struct.MessageHandle.html
