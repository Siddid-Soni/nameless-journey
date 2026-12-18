//! Native Rust runtime engine for the data-driven RPG world (*The Nameless Journey*).
//!
//! Zero Python at game time:
//! - `ml::s1_gru`: pure-Rust `GRUFiLMPolicy` + `LatentBridge` MLP + ACT temporal ensemble
//! - `ml::persona_bank`: pure-Rust `PersonaBank` residual steering vectors
//! - `ml::llama_rt`: direct FFI to `_saltmere_llama.so` (llama.cpp CUDA + GBNF grammar + LCP KV cache + h_t)
//! - `sim`: core 2D world, belief/memory mind state, AI LOD scheduler, affordances, lean prompt formatter
//! - `content`: loader + validator for `game/content/*.json` (zones, cast, items, monsters, contracts,
//!   line banks, asset manifest) - every world-specific fact lives there, never in Rust
//! - `game`: generic zone world builder, navigation, items, combat, chapters, law/social, living world,
//!   async S2 worker (`live` llama.cpp + `openai` + `fast-mock`), and the 30 Hz authoritative `GameEngine`

#![recursion_limit = "256"]
// Same convention as the Bevy client crate: wide constructor/step signatures are intentional.
#![allow(clippy::too_many_arguments)]

pub mod content;
pub mod contract;
pub mod game;
pub mod ml;
pub mod rpg;
pub mod sim;
