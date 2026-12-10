


from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# ===========================================================================
# SPAZIO DELLE AZIONI
# ===========================================================================

# Codici SUMO:
# r = rosso, G = verde, y = giallo.
COLORS = ("r", "G", "y")
ACTION_CANDIDATES = COLORS
NUM_ACTIONS = len(ACTION_CANDIDATES)

# Direzioni ammesse.
VALID_DIRECTIONS = ("N", "E", "S", "O")



def get_max_state_time():
    """restituisce la durata massima di uno stato nelle scelte possibili dell'agente"""
    return 60

# ===========================================================================
# TRANSIZIONI E REPLAY BUFFER
# ===========================================================================

@dataclass
class Transition:
    state: np.ndarray
    action_indices: tuple[int, ...]
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:

    def __init__(
        self,
        capacity: int = 50_000,
        seed: int | None = None
    ) -> None:

        if capacity <= 0:
            raise ValueError("capacity deve essere positivo.")

        self.memory: deque[Transition] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(
        self,
        state: np.ndarray,
        action_indices: Sequence[int],
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:

        self.memory.append(
            Transition(
                state=np.asarray(state, dtype=np.float32).copy(),
                action_indices=tuple(int(x) for x in action_indices),
                reward=float(reward),
                next_state=np.asarray(next_state, dtype=np.float32).copy(),
                done=bool(done),
            )
        )

    def sample(self, batch_size: int) -> list[Transition]:
        return self.rng.sample(self.memory, batch_size)

    def __len__(self) -> int:
        return len(self.memory)


# ===========================================================================
# RETE Q NON AUTOREGRESSIVA
# ===========================================================================

class QNetwork(nn.Module):
    """
    Produce simultaneamente i valori Q di tutti i semafori.

    Input:
        [batch, observation_size]

    Output:
        [batch, num_signals, num_actions]
    """

    def __init__(
        self,
        observation_size: int,
        num_signals: int,
        num_actions: int = NUM_ACTIONS,
        hidden_size: int = 256,
    ) -> None:

        super().__init__()

        self.observation_size = observation_size
        self.num_signals = num_signals
        self.num_actions = num_actions

        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_signals * num_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:

        features = self.encoder(states)
        q_values = self.head(features)

        return q_values.view(
            -1,
            self.num_signals,
            self.num_actions
        )


# ===========================================================================
# AGENTE DOUBLE DQN NON AUTOREGRESSIVO
# ===========================================================================

class DQNAgent:

    def __init__(
        self,
        link_ids: Sequence[str],
        observation_size: int = 42,
        hidden_size: int = 256,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.10,
        epsilon_decay: float = 0.990,
        batch_size: int = 64,
        replay_capacity: int = 50_000,
        target_update_frequency: int = 500,
        device: str | None = None,
        seed: int | None = None,
    ) -> None:

        # Le chiavi sono le direzioni, non gli ID numerici.
        self.link_ids = tuple(
            str(direction).upper()
            for direction in link_ids
        )

        if not self.link_ids:
            raise ValueError(
                "Devi fornire almeno una direzione."
            )

        if len(set(self.link_ids)) != len(self.link_ids):
            raise ValueError(
                "Le direzioni devono essere univoche."
            )

        if not set(self.link_ids).issubset(VALID_DIRECTIONS):
            raise ValueError(
                "Le direzioni ammesse sono N, E, S e O."
            )

        if observation_size <= 0 or hidden_size <= 0:
            raise ValueError(
                "observation_size e hidden_size devono essere positivi."
            )

        if learning_rate <= 0 or not np.isfinite(learning_rate):
            raise ValueError(
                "learning_rate deve essere positivo e finito."
            )

        if not 0.0 <= gamma <= 1.0:
            raise ValueError(
                "gamma deve essere compreso tra 0 e 1."
            )

        if not 0.0 <= epsilon_min <= epsilon_start <= 1.0:
            raise ValueError("Valori epsilon non validi.")

        if not 0.0 < epsilon_decay <= 1.0:
            raise ValueError(
                "epsilon_decay deve essere compreso tra 0 e 1."
            )

        if batch_size <= 0 or target_update_frequency <= 0:
            raise ValueError(
                "batch_size e target_update_frequency devono essere positivi."
            )

        self.num_signals = len(self.link_ids)

        self.observation_size = observation_size
        self.hidden_size = hidden_size

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency

        self.rng = random.Random(seed)

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        with torch.random.fork_rng(devices=[]):

            if seed is not None:
                torch.manual_seed(seed)

            self.policy_net = QNetwork(
                observation_size,
                self.num_signals,
                NUM_ACTIONS,
                hidden_size,
            ).to(self.device)

            self.target_net = QNetwork(
                observation_size,
                self.num_signals,
                NUM_ACTIONS,
                hidden_size,
            ).to(self.device)

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(),
            lr=learning_rate
        )

        self.replay_buffer = ReplayBuffer(
            replay_capacity,
            seed=seed
        )

        self.learn_steps = 0

    # -----------------------------------------------------------------------
    # CONVERSIONE DELLE AZIONI
    # -----------------------------------------------------------------------

    @staticmethod
    def action_to_index(action: str) -> int:

        if not isinstance(action, str):
            raise ValueError(
                "L'azione deve essere una stringa."
            )

        try:
            return ACTION_CANDIDATES.index(action)

        except ValueError as exc:
            raise ValueError(
                f"Azione {action!r} non disponibile."
            ) from exc

    @staticmethod
    def index_to_action(index: int) -> str:

        if (
            isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
        ):
            raise ValueError(
                "L'indice dell'azione deve essere un intero."
            )

        if not 0 <= index < NUM_ACTIONS:
            raise ValueError(
                f"Indice azione non valido: {index}"
            )

        return ACTION_CANDIDATES[index]

    def _normalize_action(
        self,
        action: Mapping[str, str] | Sequence[str] | Sequence[int],
    ) -> tuple[int, ...]:

        """
        Accetta:
          - un dizionario {"N": "G", "E": "r", ...};
          - una sequenza di colori;
          - una sequenza di indici interni.
        """

        if isinstance(action, Mapping):

            normalized = {
                str(key).upper(): value
                for key, value in action.items()
            }

            if set(normalized.keys()) != set(self.link_ids):
                raise ValueError(
                    "Le chiavi dell'azione devono coincidere "
                    "con le direzioni configurate."
                )

            return tuple(
                self.action_to_index(normalized[direction])
                for direction in self.link_ids
            )

        if len(action) != self.num_signals:
            raise ValueError(
                f"L'azione deve contenere {self.num_signals} elementi."
            )

        if all(
            isinstance(x, (int, np.integer))
            and not isinstance(x, (bool, np.bool_))
            for x in action
        ):

            indices = tuple(int(x) for x in action)

            if any(
                x < 0 or x >= NUM_ACTIONS
                for x in indices
            ):
                raise ValueError(
                    "Indice azione fuori intervallo."
                )

            return indices

        return tuple(
            self.action_to_index(x)
            for x in action
        )

    # -----------------------------------------------------------------------
    # CONVERSIONE DELLO STATO
    # -----------------------------------------------------------------------

    def _state_tensor(
        self,
        observation: Iterable[float]
    ) -> torch.Tensor:

        state = np.asarray(
            observation,
            dtype=np.float32
        ).reshape(-1)

        if state.size != self.observation_size:
            raise ValueError(
                f"Osservazione con {state.size} feature; "
                f"attese {self.observation_size}."
            )

        if not np.isfinite(state).all():
            raise ValueError(
                "L'osservazione contiene NaN o valori infiniti."
            )

        return torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        )

    # -----------------------------------------------------------------------
    # SCELTA DELLE AZIONI
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _greedy_action_indices(
        self,
        state_batch: torch.Tensor
    ) -> tuple[int, ...]:

        """
        Sceglie simultaneamente l'azione migliore
        per ogni direzione.
        """

        if state_batch.shape[0] != 1:
            raise ValueError(
                "_greedy_action_indices si aspetta un solo stato."
            )

        self.policy_net.eval()

        q_values = self.policy_net(state_batch)

        indices = q_values.argmax(dim=2).squeeze(0)

        self.policy_net.train()

        return tuple(
            int(x)
            for x in indices.tolist()
        )

    def select_action(
        self,
        observation: Iterable[float],
        explore: bool = True
    ) -> dict[str, str]:

        """
        Restituisce un dizionario:

        {
            "N": "G",
            "E": "r",
            "S": "G",
            "O": "y"
        }
        """

        state = self._state_tensor(
            observation
        ).unsqueeze(0)

        if explore and self.rng.random() < self.epsilon:

            indices = tuple(
                self.rng.randrange(NUM_ACTIONS)
                for _ in range(self.num_signals)
            )

        else:

            indices = self._greedy_action_indices(state)

        return {
            direction: self.index_to_action(index)
            for direction, index in zip(
                self.link_ids,
                indices
            )
        }

    # -----------------------------------------------------------------------
    # MEMORIZZAZIONE DELLE ESPERIENZE
    # -----------------------------------------------------------------------

    def remember(
        self,
        state: Iterable[float],
        action: Mapping[str, str] | Sequence[str] | Sequence[int],
        reward: float,
        next_state: Iterable[float],
        done: bool,
    ) -> None:

        state_array = np.asarray(
            state,
            dtype=np.float32
        ).reshape(-1)

        next_state_array = np.asarray(
            next_state,
            dtype=np.float32
        ).reshape(-1)

        if (
            not np.isfinite(state_array).all()
            or not np.isfinite(next_state_array).all()
        ):
            raise ValueError(
                "Stato e next_state devono contenere valori finiti."
            )

        if not np.isfinite(reward):
            raise ValueError(
                "La reward deve essere un valore finito."
            )

        if state_array.size != self.observation_size:
            raise ValueError(
                "Dimensione dello stato non coerente."
            )

        if next_state_array.size != self.observation_size:
            raise ValueError(
                "Dimensione del next_state non coerente."
            )

        indices = self._normalize_action(action)

        self.replay_buffer.add(
            state_array,
            indices,
            reward,
            next_state_array,
            done
        )

    # -----------------------------------------------------------------------
    # TARGET DOUBLE DQN
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _double_dqn_target(
        self,
        next_states: torch.Tensor
    ) -> torch.Tensor:

        """
        La policy network seleziona le azioni.
        La target network valuta le azioni selezionate.
        """

        policy_q = self.policy_net(next_states)

        best_indices = policy_q.argmax(dim=2)

        target_q = self.target_net(next_states)

        selected_q = target_q.gather(
            2,
            best_indices.unsqueeze(2)
        ).squeeze(2)

        return selected_q.sum(dim=1)

    def _joint_q_values(
        self,
        network: QNetwork,
        states: torch.Tensor,
        action_indices: torch.Tensor
    ) -> torch.Tensor:

        q_values = network(states)

        selected_q = q_values.gather(
            2,
            action_indices.unsqueeze(2)
        ).squeeze(2)

        return selected_q.sum(dim=1)

    # -----------------------------------------------------------------------
    # APPRENDIMENTO
    # -----------------------------------------------------------------------

    def learn(self) -> float | None:

        if len(self.replay_buffer) < self.batch_size:
            return None

        transitions = self.replay_buffer.sample(
            self.batch_size
        )

        states = torch.as_tensor(
            np.stack([
                t.state for t in transitions
            ]),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            np.asarray([
                t.action_indices for t in transitions
            ]),
            dtype=torch.long,
            device=self.device
        )

        rewards = torch.as_tensor(
            [t.reward for t in transitions],
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.as_tensor(
            np.stack([
                t.next_state for t in transitions
            ]),
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.as_tensor(
            [t.done for t in transitions],
            dtype=torch.float32,
            device=self.device
        )

        # Q delle azioni effettivamente eseguite.
        current_q = self._joint_q_values(
            self.policy_net,
            states,
            actions
        )

        # Target Double DQN.
        with torch.no_grad():

            next_q = self._double_dqn_target(
                next_states
            )

            targets = (
                rewards
                + self.gamma * (1.0 - dones) * next_q
            )

        loss = F.smooth_l1_loss(
            current_q,
            targets
        )

        self.optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(),
            10.0
        )

        self.optimizer.step()

        self.learn_steps += 1

        if (
            self.learn_steps
            % self.target_update_frequency == 0
        ):
            self.update_target_network()

        return float(loss.item())

    # -----------------------------------------------------------------------
    # AGGIORNAMENTO RETE TARGET
    # -----------------------------------------------------------------------

    def update_target_network(self) -> None:

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

    # -----------------------------------------------------------------------
    # DECAY EPSILON
    # -----------------------------------------------------------------------

    def decay_epsilon(self) -> None:

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # -----------------------------------------------------------------------
    # SALVATAGGIO CHECKPOINT
    # -----------------------------------------------------------------------

    def save(self, path: str | Path) -> None:

        destination = Path(path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        torch.save(
            {
                "architecture": "non_autoregressive_dqn_direction_v1",
                "observation_size": self.observation_size,
                "link_ids": self.link_ids,
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "learn_steps": self.learn_steps,
                "action_candidates": ACTION_CANDIDATES,
                "hidden_size": self.hidden_size,
            },
            destination
        )

    # -----------------------------------------------------------------------
    # CARICAMENTO CHECKPOINT
    # -----------------------------------------------------------------------

    def load(self, path: str | Path) -> None:

        checkpoint = torch.load(
            Path(path),
            map_location=self.device,
            weights_only=False
        )

        if (
            checkpoint.get("architecture")
            != "non_autoregressive_dqn_direction_v1"
        ):
            raise ValueError(
                "Checkpoint incompatibile con questa architettura."
            )

        if (
            checkpoint["observation_size"]
            != self.observation_size
        ):
            raise ValueError(
                "Dimensione dello stato diversa."
            )

        if checkpoint["hidden_size"] != self.hidden_size:
            raise ValueError(
                "Dimensione hidden_size diversa."
            )

        if tuple(checkpoint["link_ids"]) != self.link_ids:
            raise ValueError(
                "Le direzioni o il loro ordine non coincidono."
            )

        if tuple(checkpoint["action_candidates"]) != ACTION_CANDIDATES:
            raise ValueError(
                "Spazio delle azioni diverso."
            )

        self.policy_net.load_state_dict(
            checkpoint["policy_net"]
        )

        self.target_net.load_state_dict(
            checkpoint["target_net"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        self.epsilon = float(
            checkpoint["epsilon"]
        )

        self.learn_steps = int(
            checkpoint["learn_steps"]
        )

        print(
            f"Checkpoint caricato correttamente da: {path}"
        )

    # -----------------------------------------------------------------------
    # DEBUG Q-VALUE
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def debug_q_values(
        self,
        observation: Iterable[float]
    ) -> None:

        state = self._state_tensor(
            observation
        ).unsqueeze(0)

        self.policy_net.eval()

        q_values = self.policy_net(
            state
        ).squeeze(0)

        for position, direction in enumerate(self.link_ids):

            values, indices = torch.topk(
                q_values[position],
                k=NUM_ACTIONS
            )

            print(f"\nDirezione {direction}")

            for value, index in zip(
                values.tolist(),
                indices.tolist()
            ):

                action = self.index_to_action(index)

                print(
                    f"Azione: {action} | Q-value: {value:.5f}"
                )

        self.policy_net.train()
