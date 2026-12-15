//! Population simulation — **reserved slot**.
//!
//! Large living worlds need every NPC to exist all the time, but only the
//! few near the player can afford full detail. This crate will hold the
//! game-agnostic machinery for that; the game supplies the people, places,
//! rules and decisions. Nothing lives here yet: the first implementation is
//! in the EVERWORLD: PRISON app (`prison/src/sim/`, described in
//! `prison/docs/sim-architecture.md`), and pieces move here once a second
//! game needs them or they have stopped changing.
//!
//! # The contract the engine will provide
//!
//! - **Agent storage**: generational ids (stale ids never alias) over
//!   slot storage; later hot/cold split (SoA) for the per-frame fields.
//! - **Simulation LOD**: importance → tiers (Full / Near / Far / Dormant)
//!   with hysteresis, per-tier think intervals, round-robin scheduling
//!   within per-frame budgets, catch-up by elapsed time.
//! - **Tick pipeline**: re-tier → pick due agents → *think* in parallel on
//!   a read-only view → *apply* intents sequentially in id order. Thinking
//!   never writes; applying validates every intent against the rules, so
//!   the result is deterministic whatever the thread count.
//! - **Events**: a time-ordered ring that agents *pull* from (each keeps
//!   the newest id it saw) instead of broadcast; reactions emit secondary
//!   events, which is how news spreads. Later: a spatial index.
//! - **Memory**: small decaying per-agent fact sets that reinforce on
//!   repetition (suspicion, grudges are read from it).
//! - **Brains**: a `Brain` trait (situation in, intents out) and an
//!   `ExternalMind` slot for minds outside the frame loop — e.g. an AI
//!   service driving one character with the player's API key — which post
//!   snapshots, poll proposals, never block, and fall back to the default
//!   brain; their proposals pass the same validation.
//! - **Embodiment**: the scene owns bodies for some agents, syncs their
//!   positions back, and drives them from the agent's activity.
//!
//! # Staying in games
//!
//! Roles, needs, timetables, places, utility scoring, dialogue lines and
//! which events exist are game content.
//!
//! # Engine pieces this will build on
//!
//! A persistent job system (the prison uses scoped threads per frame), the
//! navmesh / crowd avoidance for embodied agents, and GPU crowd rendering
//! (vertex animation textures) for the Near tier.
