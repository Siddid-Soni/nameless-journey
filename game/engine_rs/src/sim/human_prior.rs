//! Pure-Rust `HumanPriorSystem1` fallback kinematic controller (used for `--fast-mock` or when S1 weights are absent).

use crate::sim::mind::NpcAgent;
use crate::sim::types::{MotorAction, dist2d, wrap_angle};
use crate::sim::world::World;

pub fn step_human_prior(agent: &NpcAgent, world: &World) -> MotorAction {
    let body = &world.bodies[&agent.npc_id];
    let pos = body.pos();
    let max_speed = body.max_speed * (0.65 + 0.35 * agent.persona.pace as f64);

    let intent_name = agent
        .current_intent
        .as_ref()
        .map(|i| i.intent.as_str())
        .unwrap_or("hold_position");

    let mut vx = 0.0;
    let mut vy = 0.0;
    let mut facing = body.facing;
    let mut misc = "none".to_string();

    if matches!(intent_name, "flee" | "back_away") {
        let threat = agent
            .current_intent
            .as_ref()
            .and_then(|i| i.target_pos)
            .or_else(|| agent.beliefs.entity_pos("player"));
        if let Some(th) = threat {
            let dx = pos[0] - th[0];
            let dy = pos[1] - th[1];
            let d = dx.hypot(dy).max(1e-4);
            let spd = if intent_name == "flee" { max_speed } else { max_speed * 0.6 };
            vx = (dx / d) * spd;
            vy = (dy / d) * spd;
            facing = if intent_name == "flee" {
                vy.atan2(vx)
            } else {
                (-dy).atan2(-dx)
            };
        }
    } else if matches!(intent_name, "approach" | "confront" | "investigate_lkp" | "pursue") {
        let target = agent
            .current_intent
            .as_ref()
            .and_then(|i| i.target_pos)
            .or(agent.activity.target_pos);
        if let Some(t) = target {
            let dx = t[0] - pos[0];
            let dy = t[1] - pos[1];
            let d = dx.hypot(dy);
            let stop_d = if intent_name == "confront" { 1.4 } else { 1.1 };
            if d > stop_d {
                let spd = max_speed * (d / 1.5).clamp(0.4, 1.0);
                vx = (dx / d) * spd;
                vy = (dy / d) * spd;
            }
            if d > 1e-4 {
                facing = dy.atan2(dx);
            }
        }
    } else if matches!(intent_name, "converse" | "warn_off" | "observe" | "greet") {
        if let Some(t) = agent
            .current_intent
            .as_ref()
            .and_then(|i| i.target_pos)
            .or_else(|| agent.beliefs.entity_pos("player"))
        {
            let dx = t[0] - pos[0];
            let dy = t[1] - pos[1];
            if dx.hypot(dy) > 1e-4 {
                facing = dy.atan2(dx);
            }
        }
    } else if let Some(goal) = agent.activity.target_pos {
        let d = dist2d(pos, goal);
        if d > agent.activity.wander_radius.max(0.45) {
            let dx = goal[0] - pos[0];
            let dy = goal[1] - pos[1];
            let spd = (max_speed * 0.72) * (d / 1.2).clamp(0.35, 1.0);
            vx = (dx / d) * spd;
            vy = (dy / d) * spd;
            facing = dy.atan2(dx);
        }
    }

    if body.armed {
        misc = "draw_weapon".into();
    }

    MotorAction {
        vx,
        vy,
        facing_rad: wrap_angle(facing),
        misc_action: misc,
        interrupt_prob: 0.0,
        interrupt_triggered: None,
    }
}
