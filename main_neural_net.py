
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
import copy 
import pathlib
import random

import game_code as gm

#hyper parameters:

DIM_IN = 61*4 + 2 #the dim of the input state
MASK = gm.generate_mask().astype(np.bool) # helpful mask

FILENAME = "abalone_network_small.pt"
FOLDERPATH = "./models"

EPOCHS = 5000 # number of games played:)
MAX_LENGTH = 200 # of a game 
TRAIN_LENGTH = 2 # train after every TRAIN_LENGTH moves
BATCH_SIZE = 64 # takes that many random moves to train on during the step
SAVE_EVERY = 100 # saves the network every SAVE_EVERY games
BUFFER_LENGTH = 10000 # how many moves buffer stores 
LEARNING_RATE = 0.0001 


PUSH_REWARD = 1.0 # for pushing a ball of the edge
WIN_REWARD = 20 # for winning the game

GAMMA = 0.99 # the gamma in the bellman equation

EPSGREEDY = 0.01 # probability of choosing random moves

device = t.device("mps" if t.mps.is_available() else "cpu")

class myDenseNetwork(nn.Module):
    def __init__(self, dim_in):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(dim_in , 512),
            nn.ReLU(),
            nn.Linear(512 , 1024),
            nn.ReLU(),
            nn.Linear(1024 , 256),
            nn.ReLU(),
            nn.Linear(256,32),
            nn.ReLU(),
            nn.Linear(32, 1 ),
        )
    def forward(self, state_move):
        return self.model(state_move).squeeze(-1)

class SmallDenseNetwork(nn.Module):
    def __init__(self, dim_in):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(dim_in , 512),
            nn.ReLU(),
            nn.Linear(512 , 256),
            nn.ReLU(),
            nn.Linear(256,32),
            nn.ReLU(),
            nn.Linear(32, 1 ),
        )
    def forward(self, state_move):
        return self.model(state_move).squeeze(-1)


def legal_moves(board, player):
    normal, broadside = gm.find_all_moves(board, player)
    return normal + broadside

def apply_move(board, m):
    new = board.copy()
    if len(m) == 2:
        pos , dir = m
        return gm.move(new , pos , dir)
    if len(m) == 4:
        pos , dir, length, dirbroad = m
        return gm.move_broadside(new , pos , dir , length, dirbroad)
    return new 

def lost(board, player):
    return gm.count_score(board)[player-1]

def encode(board, after, player):
    b = board[MASK] 
    a = after[MASK]
    return np.concat([ (b == player).astype(int),  (b == (3 -player)).astype(int)  , (a == player).astype(int) , (a == (3 - player)).astype(int) , [lost(after, player) / 6, lost(after, (3- player)) / 6]])

def evaluate_moves(net, board, player):
    moves = legal_moves(board , player)
    afters = [ apply_move(board , m) for m in moves]
    states = np.stack([ encode(board, after, player)  for after in afters] , dtype=np.float32)
    with t.no_grad():
        q_values = net(t.from_numpy(states).to(device)).cpu().numpy()
    return moves , afters , states , q_values

class ReplayBuffer:
    def __init__(self, size, dim):
        self.x = np.zeros((size, dim), dtype=np.float32)
        self.y = np.zeros(size, dtype=np.float32)
        self.size, self.n, self.pos = size, 0, 0

    def add(self, x, y):
        self.x[self.pos], self.y[self.pos] = x, y
        self.pos = (self.pos + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, k):
        idx = np.random.randint(0, self.n, k)
        return t.from_numpy(self.x[idx]).to(device), t.from_numpy(self.y[idx]).to(device)

def train_step(net, opt, buffer):
    x , y = buffer.sample( BATCH_SIZE)
    loss = F.mse_loss(net(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()

def play_training_game(net, opt, buffer):
    board = gm.starting_pos()
    player = 1
    datapiece = None
    losses = []
    for i in range(MAX_LENGTH):
        moves , afters , states , q_values = evaluate_moves(net, board, player)
        if datapiece != None:
            buffer.add( datapiece[0] , datapiece[1] - GAMMA * np.max(q_values))
        k = random.randint( 0 , len(states) - 1 ) if random.random() < EPSGREEDY else int(np.argmax(q_values))
        after, state = afters[k], states[k]
        opp = 3 - player
        pushed = lost(after, opp) - lost(board, opp)
        reward = PUSH_REWARD * pushed
        if lost(after, opp) >= 6:
            buffer.add(state, reward + WIN_REWARD)
            return player, i + 1, losses
        datapiece = (state, reward)
        board, player = after, opp
        if i % TRAIN_LENGTH == 0 and buffer.n > 10 * BATCH_SIZE:
            l = train_step(net , opt , buffer)
            losses.append(l)
    if datapiece != None:
        buffer.add(datapiece[0], datapiece[1])
    return 0, MAX_LENGTH, losses

if __name__ == "__main__":
    net = SmallDenseNetwork(DIM_IN).to(device)
    opt = optim.Adam(params=net.parameters() , lr=LEARNING_RATE)
    buf = ReplayBuffer( BUFFER_LENGTH , DIM_IN)
    for i in range(EPOCHS):
        result , length , losses = play_training_game(net , opt , buf)
        avg_loss = np.mean(losses) if losses else float("nan")
        print(f"game number: {i:5d}, result: {result:1d},  moves: {length:3d},  loss: {avg_loss:.4f}")
        if i % SAVE_EVERY == 0:
            folder = pathlib.Path(FOLDERPATH)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / FILENAME
            t.save(net.state_dict(), path)





    


    



        
        









    

    