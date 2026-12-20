"""FastAPI web app for the tic-tac-toe Q-learning agent.

Run:  uvicorn app:app --reload
Then open http://127.0.0.1:8000

On startup the agent is trained with the default parameters (same as your
script) and evaluated against random and perfect opponents. You can retrain
from the web page with your own parameters at any time.
"""
import random
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tic_tac_toe_env import TicTacToeRLEnv

MAX_STEPS = 40
EVAL_GAMES = 2000          # games per opponent when evaluating a trained model


# ---------------------------------------------------------------- training
class TrainParams(BaseModel):
    alpha: float = Field(0.1, gt=0, le=1)                 # learning rate
    gamma: float = Field(0.95, ge=0, le=1)                # discount factor
    epsilon: float = Field(1.0, ge=0, le=1)               # starting exploration
    epsilon_decay: float = Field(0.9995, gt=0, le=1)
    epsilon_min: float = Field(0.01, ge=0, le=1)
    episodes: int = Field(30000, ge=100, le=300000)
    opponent: Literal["random", "perfect", "mixed"] = "mixed"   # training opponent
    random_prob: float = Field(0.6, ge=0, le=1)           # only used when mixed


def pick_action(q: np.ndarray, board) -> int:
    """Greedy move from the Q-table, restricted to legal squares.
    (Unseen states have all-zero Q-values, so a plain argmax could pick an
    occupied square. Masking avoids that.) Ties are broken randomly."""
    state = sum(int(v) * 3**i for i, v in enumerate(board))
    legal = [i for i in range(9) if board[i] == 0]
    best = max(q[state][i] for i in legal)
    return random.choice([i for i in legal if q[state][i] == best])


def train_q_table(p: TrainParams, on_progress=None) -> np.ndarray:
    env = TicTacToeRLEnv(MAX_STEPS)
    q = np.zeros((env.observation_space.n, env.action_space.n))
    epsilon = p.epsilon
    report_every = max(1, p.episodes // 100)

    for episode in range(p.episodes):
        if p.opponent == "mixed":
            env.change_opponent("random" if random.random() < p.random_prob else "perfect")
        else:
            env.change_opponent(p.opponent)

        state, _ = env.reset()

        for _ in range(MAX_STEPS):
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(q[state, :]))

            next_state, reward, done, truncated, _ = env.step(action)
            next_max = 0 if done else np.max(q[next_state, :])
            q[state, action] += p.alpha * (reward + p.gamma * next_max - q[state, action])
            state = next_state

            if done or truncated:
                break

        epsilon = max(p.epsilon_min, epsilon * p.epsilon_decay)

        if on_progress and (episode + 1) % report_every == 0:
            on_progress((episode + 1) / p.episodes)

    return q


def evaluate(q: np.ndarray, opponent: str, n: int = EVAL_GAMES) -> dict:
    """Play n games with the model's raw greedy move (np.argmax, no legal-move
    masking), exactly like the tests in your script. So illegal moves and
    truncated games can show up if the model picks an occupied square."""
    env = TicTacToeRLEnv(MAX_STEPS, opponent)
    counts = {"win": 0, "lose": 0, "draw": 0, "truncated": 0}
    illegal = 0

    for _ in range(n):
        state, _ = env.reset()
        for _ in range(MAX_STEPS):
            state, _, done, truncated, info = env.step(int(np.argmax(q[state, :])))

            if info["result"] == "illegal":
                illegal += 1

            if done or truncated:
                if info["result"] in counts:
                    counts[info["result"]] += 1
                break

    return {
        "games": n,
        "wins": counts["win"],
        "draws": counts["draw"],
        "losses": counts["lose"],
        "truncated": counts["truncated"],
        "illegal": illegal,       # total illegal moves attempted
    }


# ---------------------------------------------------------------- model state
model = {
    "q": np.zeros((3**9, 9)),
    "status": "idle",         # "idle" | "training"
    "progress": 0.0,
    "params": TrainParams().model_dump(),
    "stats": None,            # {"random": {...}, "perfect": {...}}
    "seconds": None,
    "error": None,
}
train_lock = threading.Lock()


def _set_progress(x: float):
    model["progress"] = x


def run_training(p: TrainParams):
    """Train, evaluate, then swap in the new model. Caller holds train_lock."""
    try:
        start = time.time()
        model.update(status="training", progress=0.0, error=None)
        q = train_q_table(p, _set_progress)
        stats = {"random": evaluate(q, "random"), "perfect": evaluate(q, "perfect")}
        model.update(q=q, params=p.model_dump(), stats=stats, seconds=round(time.time() - start, 1))
    except Exception as e:  # surface the error to the UI instead of dying silently
        model["error"] = str(e)
    finally:
        model.update(status="idle", progress=1.0)
        train_lock.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Training with default parameters...")
    train_lock.acquire()
    run_training(TrainParams())      # synchronous: the app is ready once this finishes
    print(f"Done in {model['seconds']} s")
    yield


app = FastAPI(title="Tic-Tac-Toe vs Q-learning AI", lifespan=lifespan)


@app.get("/api/model")
def get_model():
    return {k: model[k] for k in ("status", "progress", "params", "stats", "seconds", "error")}


@app.post("/api/train", status_code=202)
def train(params: TrainParams):
    if not train_lock.acquire(blocking=False):
        raise HTTPException(409, "Training is already running.")
    threading.Thread(target=run_training, args=(params,), daemon=True).start()
    return {"started": True}


# ---------------------------------------------------------------- game logic
# board values: 0 empty, 1 = AI (X), 2 = human (O)  -- same encoding as the env
WIN_LINES = TicTacToeRLEnv.WIN_LINES
games: dict[str, dict] = {}


def winning_line(board):
    for line in WIN_LINES:
        a, b, c = line
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return list(line)
    return None


def status_of(board):
    line = winning_line(board)
    if line:
        return ("ai_win" if board[line[0]] == 1 else "human_win"), line
    if all(v != 0 for v in board):
        return "draw", None
    return "playing", None


def snapshot(game_id, game, last_ai_move=None):
    status, line = status_of(game["board"])
    return {
        "game_id": game_id,
        "board": game["board"],
        "status": status,
        "line": line,
        "ai_move": last_ai_move,
    }


class NewGame(BaseModel):
    human_first: bool = True


class Move(BaseModel):
    game_id: str
    cell: int


@app.post("/api/new")
def new_game(req: NewGame):
    game_id = uuid.uuid4().hex
    game = {"board": [0] * 9}
    games[game_id] = game

    first_ai = None
    if not req.human_first:
        first_ai = pick_action(model["q"], game["board"])
        game["board"][first_ai] = 1

    return snapshot(game_id, game, first_ai)


@app.post("/api/move")
def play(req: Move):
    game = games.get(req.game_id)
    if game is None:
        raise HTTPException(404, "Game not found. Start a new game.")

    board = game["board"]
    if status_of(board)[0] != "playing":
        raise HTTPException(400, "This game is already over.")
    if not 0 <= req.cell <= 8 or board[req.cell] != 0:
        raise HTTPException(400, "That square is taken or invalid.")

    board[req.cell] = 2
    ai = None
    if status_of(board)[0] == "playing":
        ai = pick_action(model["q"], board)
        board[ai] = 1

    return snapshot(req.game_id, game, ai)


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
