import random
from typing import Any

import numpy as np
from gymnasium import logger
from gymnasium.spaces import Box, Dict, Discrete
from pettingzoo.utils import wrappers
from pettingzoo.utils.env import AECEnv

from mahjong import Action, Game

NUM_TILE_ACTIONS = 34
PASS_ACTION = 34
CHOW_ACTION = 35
PONG_ACTION = 36
KONG_ACTION = 37
WIN_ACTION = 38
ACTION_SPACE_SIZE = 39

OBSERVATION_CHANNELS = 26
OBSERVATION_SHAPE = (OBSERVATION_CHANNELS, NUM_TILE_ACTIONS)
OBS_OWN_HAND_SLICE = slice(0, 4)
OBS_OWN_DECLARATION_SLICE = slice(4, 8)
OBS_DOWNSTREAM_DECLARATION_SLICE = slice(8, 12)
OBS_ACROSS_DECLARATION_SLICE = slice(12, 16)
OBS_UPSTREAM_DECLARATION_SLICE = slice(16, 20)
OBS_RIVER_SLICE = slice(20, 24)
OBS_CANDIDATE_TILE_PLANE = 24
OBS_CANDIDATE_MELD_PLANE = 25

_ACCEPT_ACTION_BY_TYPE: dict[Action, int] = {
    Action.CHOW: CHOW_ACTION,
    Action.PONG: PONG_ACTION,
    Action.KONG: KONG_ACTION,
    Action.CLOSEDKONG: KONG_ACTION,
    Action.ADDKONG: KONG_ACTION,
    Action.WIN: WIN_ACTION,
}


def env(render_mode: str | None = None):
    wrapped = raw_env(render_mode=render_mode)
    wrapped = wrappers.AssertOutOfBoundsWrapper(wrapped)
    wrapped = wrappers.OrderEnforcingWrapper(wrapped)
    return wrapped


def raw_env(render_mode: str | None = None) -> "MahjongEnv":
    return MahjongEnv(render_mode=render_mode)


class MahjongEnv(AECEnv):
    metadata = {"render_modes": ["human"], "name": "mahjong_env_v0"}

    def __init__(self, render_mode: str | None = None):
        super().__init__()
        self.possible_agents = [f"player_{i}" for i in range(4)]
        self.agent_name_mapping = {
            agent: idx for idx, agent in enumerate(self.possible_agents)
        }
        self._observation_spaces = {
            agent: Dict(
                {
                    "observation": Box(
                        low=0, high=1, shape=OBSERVATION_SHAPE, dtype=np.int8
                    ),
                    "action_mask": Box(
                        low=0, high=1, shape=(ACTION_SPACE_SIZE,), dtype=np.int8
                    ),
                }
            )
            for agent in self.possible_agents
        }
        self._action_spaces = {
            agent: Discrete(ACTION_SPACE_SIZE) for agent in self.possible_agents
        }
        self.render_mode = render_mode
        self._rng: random.Random | None = None
        self.game = Game()
        self.agents: list[str] = []
        self.rewards: dict[str, float] = {}
        self._cumulative_rewards: dict[str, float] = {}
        self.terminations: dict[str, bool] = {}
        self.truncations: dict[str, bool] = {}
        self.infos: dict[str, dict[str, Any]] = {}
        self.agent_selection: str = self.possible_agents[0]
        self._skip_agent_selection: str | None = None

    def observation_space(self, agent: str):
        return self._observation_spaces[agent]

    def action_space(self, agent: str):
        return self._action_spaces[agent]

    def render(self):
        if self.render_mode is None:
            logger.warn(
                "You are calling render method without specifying any render mode."
            )
            return
        print(self.game.state)

    def close(self):
        pass

    def reset(self, seed: int | None = None, options: dict | None = None) -> None:
        if seed is not None:
            self._rng = random.Random(seed)
        self.game = Game(rng=self._rng)
        self.game.init_game()
        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self._skip_agent_selection = None
        self._sync_state_from_game()
        if self.render_mode == "human":
            self.render()

    def step(self, action) -> None:
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            self._was_dead_step(action)
            return

        if isinstance(action, (bool, np.bool_)) or not isinstance(
            action, (int, np.integer)
        ):
            raise ValueError(
                f"Invalid action {action!r} for live agent {self.agent_selection}"
            )

        agent = self.agent_selection
        action_int = int(action)
        mask = self._get_action_mask(agent)
        if action_int < 0 or action_int >= ACTION_SPACE_SIZE or mask[action_int] == 0:
            raise ValueError(f"Illegal action {action_int} for agent {agent}")

        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()

        next_action = self._get_next_action()
        assert next_action is not None
        if next_action["type"] == Action.DISCARD:
            game_action = action_int
        else:
            game_action = 0 if action_int == PASS_ACTION else 1

        self.game.step(game_action)
        if self.render_mode == "human":
            self.render()

        if self.game.over:
            if self.game.state["win"]:
                winner = f"player_{self.game.turn}"
                self.rewards = {
                    a: (1.0 if a == winner else -1.0) for a in self.agents
                }
            else:
                self.rewards = {a: 0.0 for a in self.agents}
            self.terminations = {a: True for a in self.agents}
            self.infos = {a: self._get_info(a) for a in self.agents}
            self._accumulate_rewards()
            self._deads_step_first()
        else:
            self._sync_state_from_game()
            self._accumulate_rewards()

    def observe(self, agent: str) -> dict[str, np.ndarray]:
        player_idx = self.agent_name_mapping[agent]
        self_player = self.game.players[player_idx]
        num_players = len(self.game.players)
        blocks = [
            self_player.hand.observation(),
            self_player.declaration.observation(),
            *(
                self.game.players[
                    (player_idx + offset) % num_players
                ].declaration.observation()
                for offset in range(1, num_players)
            ),
            self.game.board.river_observation(),
            self._candidate_observation(player_idx),
        ]
        observation = np.concatenate(blocks, axis=0)
        return {
            "observation": observation.astype(np.int8, copy=False),
            "action_mask": self._get_action_mask(agent),
        }

    def _candidate_observation(self, player_idx: int) -> np.ndarray:
        candidate = np.zeros((2, NUM_TILE_ACTIONS), dtype=np.int8)
        next_action = self._get_next_action()
        if next_action is None or next_action["player"] != player_idx:
            return candidate

        action_type = next_action["type"]
        if action_type == Action.DISCARD:
            return candidate

        if action_type in (Action.CHOW, Action.PONG, Action.KONG):
            candidate[0, int(self.game.board.river[-1])] = 1
            for tile in next_action["tile"]:
                candidate[1, int(tile)] = 1
        elif action_type == Action.CLOSEDKONG:
            meld = next_action["tile"]
            candidate[0, int(meld.tiles[0])] = 1
            for tile in meld:
                candidate[1, int(tile)] = 1
        elif action_type == Action.ADDKONG:
            tile_idx = int(next_action["tile"])
            candidate[0, tile_idx] = 1
            candidate[1, tile_idx] = 1
        elif action_type == Action.WIN:
            self_player = self.game.players[player_idx]
            if len(self_player.hand.tiles) % 3 == 1:
                trigger_tile = self.game.board.river[-1]
            else:
                trigger_tile = self_player.hand.tiles[-1]
            candidate[0, int(trigger_tile)] = 1
        return candidate

    def _get_next_action(self) -> dict[str, Any] | None:
        if self.game.over or not self.game.next_step:
            return None
        next_step = self.game.next_step[0]
        return next(iter(next_step.values()))

    def _sync_state_from_game(self) -> None:
        next_action = self._get_next_action()
        assert next_action is not None
        self.agent_selection = f"player_{next_action['player']}"
        self.infos = {agent: self._get_info(agent) for agent in self.agents}

    def _get_action_mask(self, agent: str) -> np.ndarray:
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=np.int8)
        next_action = self._get_next_action()
        if next_action is None:
            return mask
        player_idx = self.agent_name_mapping[agent]
        if next_action["player"] != player_idx:
            return mask
        action_type = next_action["type"]
        if action_type == Action.DISCARD:
            mask[:NUM_TILE_ACTIONS] = self.game.players[player_idx].hand.mask()
        else:
            mask[PASS_ACTION] = 1
            mask[_ACCEPT_ACTION_BY_TYPE[action_type]] = 1
        return mask

    def _get_info(self, agent: str) -> dict[str, Any]:
        player_idx = self.agent_name_mapping[agent]
        self_player = self.game.players[player_idx]
        dark_tiles = list(self.game.board.wall)
        for player in self.game.players:
            if player.turn == self_player.turn:
                continue
            dark_tiles.extend(player.hand.tiles)
        next_action = self._get_next_action()
        action_type = (
            next_action["type"]
            if next_action is not None and next_action["player"] == player_idx
            else None
        )
        return {
            "hand": sorted(self_player.hand.tiles),
            "dark": dark_tiles,
            "action_type": action_type,
        }
