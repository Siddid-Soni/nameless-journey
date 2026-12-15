//! Native Rust runtime engine for SALTMERE: CURFEW BELL.
//!
//! Zero Python at game time:
//! - `ml::s1_gru`: pure-Rust `GRUFiLMPolicy` + `LatentBridge` MLP + ACT temporal ensemble
//! - `ml::persona_bank`: pure-Rust `PersonaBank` residual steering vectors
//! - `ml::llama_rt`: direct FFI to `_saltmere_llama.so` (llama.cpp CUDA + GBNF grammar + LCP KV cache + h_t)
//! - `sim`: core 2D world, belief/memory mind state, AI LOD scheduler, affordances, lean prompt formatter
//! - `game`: Saltmere harbor world builder, navigation, items, combat, 4-act story, law/social, living world,
//!   async S2 worker (`live` llama.cpp + `fast-mock`), and 30 Hz authoritative `SaltmereGameEngine`

#![recursion_limit = "256"]

pub mod game;
pub mod ml;
pub mod sim;
