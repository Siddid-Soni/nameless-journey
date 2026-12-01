"""npc-bench: deterministic 30 Hz headless harness, 7-deficit NPC benchmark and human-like data factory.

Pure Python + numpy.  WP1 provides the engine, mind-state modules and the
7-deficit scorecard; WP2 adds the egocentric observation encoder
(:mod:`npc_bench.obs_encoder`), the human-prior System-1 expert
(:mod:`npc_bench.human_priors`), the System-1 trajectory factory
(``python -m npc_bench.data_gen``), the anti-chatbot System-2 pipeline
(``python -m npc_bench.s2_data_pipeline``) and the HTML5 replay exporter
(:mod:`npc_bench.viz`).  WP2.5 / 2.5b add multi-world story canons, named character
dossiers and social ties (:mod:`npc_bench.canon_pack`), transient stress / patience, audience
awareness, decoupled aggression, canon-aware contrastive / audience / multi-turn System-2 data and
multi-teacher routing.  WP2.6 adds the living world: semantic activity spots, live world beats, a
deterministic everyday :class:`~npc_bench.mind_state.RoutineScheduler` with System-2 agenda mutation,
embodied ``pace`` / ``linger`` movement, the ``bayview_promenade`` train world, Scenario 8 and
routine / reality-probe System-2 rows.  Neural System-1 policies and SLM System-2 brains plug
into :class:`~npc_bench.interfaces.BaseSystem1Policy` and
:class:`~npc_bench.interfaces.BaseSystem2Brain` without touching the engine.
"""
from .canon_pack import WORLDS, CharacterCard, WorldCanon, apply_canon_cast, assign_canon_cast, list_world_ids
from .human_priors import HumanPriorSystem1
from .interfaces import BaseSystem1Policy, BaseSystem2Brain, System1Observation, System2Request
from .obs_encoder import ACTION_DIM, COND_DIM, OBS_DIM, EgocentricObsEncoder
from .reference_agents import ReferenceSystem1, ReferenceSystem2
from .mind_state import RoutineScheduler
from .scenarios import ALL_SCENARIOS, LivingNeighborhoodRoutine, run_all
from .scheduler import AILODScheduler, KVPrefixFormatter, TickHarness
from .types import DT, TICK_HZ
from .world import NavGrid, World

__version__ = "0.2.6"

__all__ = [
    "ACTION_DIM", "ALL_SCENARIOS", "AILODScheduler", "CharacterCard", "WORLDS", "WorldCanon", "apply_canon_cast",
    "assign_canon_cast", "list_world_ids", "BaseSystem1Policy", "BaseSystem2Brain", "COND_DIM", "DT",
    "EgocentricObsEncoder", "HumanPriorSystem1", "KVPrefixFormatter", "LivingNeighborhoodRoutine", "NavGrid",
    "OBS_DIM", "ReferenceSystem1", "RoutineScheduler",
    "ReferenceSystem2", "System1Observation", "System2Request", "TICK_HZ", "TickHarness", "World", "__version__",
    "run_all",
]
