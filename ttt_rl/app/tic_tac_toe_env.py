from gymnasium import spaces
import numpy as np
import random


class TicTacToeRLEnv:
  WIN_LINES = [(0,1,2), (3,4,5), (6,7,8),   # horizontal
               (0,3,6), (1,4,7), (2,5,8),   # vertical
               (0,4,8), (2,4,6)]            # diagonal


  def __init__(self, max_steps, opponent="random"):
    self.observation_space = spaces.Discrete(3 ** 9)
    self.action_space = spaces.Discrete(9)
    self.board = np.zeros(9, dtype=int)
    self.steps = 0
    self.max_steps = max_steps
    self.minimax_cache = {}
    self.opponent = opponent


  def win(self):
    for a, b, c in self.WIN_LINES:
      if self.board[a] != 0 and self.board[a] == self.board[b] == self.board[c]:
        return True
      
    return False
  

  def full(self):
    return all(v != 0 for v in self.board)

  
  def get_state_index(self):
    index = 0

    for i in range(9):
      index += int(self.board[i]) * (3 ** i)

    return index


  def random_opponent(self):
    action = random.randint(0, 8)

    while self.board[action] != 0:
      action = random.randint(0, 8)

    return action


  def change_opponent(self, opponent="random"):
    self.opponent = opponent

    
  def opponent_move(self):
    if self.opponent == "random":
      return self.random_opponent()
    
    elif self.opponent == "perfect":
      return self.perfect_opponent()
    
    elif self.opponent == "human":
      return self.human_opponent()


  # valid moves  : -1
  # illegal moves: -10
  # winning moves: +20
  # losing moves : -20
  # drawing moves: +5
  def step(self, action):
    # truncate if episode is too long
    self.steps += 1
    if self.steps >= self.max_steps:
      return (self.get_state_index(), 0, False, True, {"result": "truncated"})
    
    # check for illegal moves
    elif self.board[action] != 0:
      return (self.get_state_index(), -10, False, False, {"result": "illegal"})
    
    # ai moves
    self.board[action] = 1

    # check for ai wins
    if self.win():
      return (self.get_state_index(), 20, True, False, {"result": "win"})
    
    # check for draws
    elif self.full():
      return (self.get_state_index(), 5, True, False, {"result": "draw"})
    
    # opponent moves
    self.board[self.opponent_move()] = 2

    # check for opponent wins
    if self.win():
      return (self.get_state_index(), -20, True, False, {"result": "lose"})
    
    # check for draws
    elif self.full():
      return (self.get_state_index(), 5, True, False, {"result": "draw"})
    
    # return
    return (self.get_state_index(), -1, False, False, {"result": "valid"})


  def reset(self):
    # reset board and steps
    self.board[:] = 0
    self.steps = 0
    info = "O"

    # decide if ai or opponent goes first
    if random.randint(0, 1) == 1:
      self.board[self.opponent_move()] = 2
      info = "X"
    
    return (self.get_state_index(), {"info": info})
  

  def render(self):
    symbols = ["-", "X", "O"]

    for i in range(9):  
      if i % 3 == 0:
        print("")

      print(f"{symbols[self.board[i]]} ", end="")

    print("\n")

  
  def close(self):
    ...


  def score_move(self, i, player):
    """Place `player` at square i, score the result from the opponent's (2)
    point of view, then undo the move."""
    empties = int((self.board == 0).sum())   # empties before the move

    self.board[i] = player

    if self.win():
      score = empties if player == 2 else -empties   # faster wins score higher

    elif empties == 1:
      score = 0                                      # board full, draw
      
    else:
      score = self.minimax(3 - player)               # other player moves next
    self.board[i] = 0                                # undo

    return score


  def minimax(self, player):
    key = (tuple(int(v) for v in self.board), player)

    if key in self.minimax_cache:
      return self.minimax_cache[key]

    scores = [self.score_move(i, player) for i in range(9) if self.board[i] == 0]
    score = max(scores) if player == 2 else min(scores)

    self.minimax_cache[key] = score
    return score


  def perfect_opponent(self):
    best_score = None
    best_moves = []

    for i in range(9):
      if self.board[i] == 0:
        score = self.score_move(i, 2)

        if best_score is None or score > best_score:
          best_score = score
          best_moves = [i]

        elif score == best_score:
          best_moves.append(i)

    return random.choice(best_moves)
  

  def human_opponent(self):
    self.render()
    action = int(input("Enter move (0-8): ").strip())
    
    while action < 0 or action > 8 or self.board[action] != 0:
      print("Illegal move")
      action = int(input("Enter move (0-8)").strip())

    return action
  

# DEBUG
if __name__ == "__main__":
  env = TicTacToeRLEnv(max_steps=50)
  env.board[:] = [1, 1, 0, 2, 2, 0, 0, 0, 0]
  print(env.perfect_opponent())