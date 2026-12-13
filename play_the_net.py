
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
import main_neural_net as mnn

#hyper parameters:



MODELINUSE = "SmallModel" #if you want to play a different model please change this const.

DIM_IN = 61*4 + 2 #the dim of the input state
MASK = gm.generate_mask().astype(np.bool) # helpful mask

FOLDERPATH = "./models"

HUMAN = 1              
BOT = 3 - HUMAN

DIRS = {"E": (0, 1, 0), "W": (0, -1, 0),
        "SE": (1, 0, 0), "NW": (-1, 0, 0),
        "NE": (0, 0, 1), "SW": (0, 0, -1)}
SYMBOLS = { 0:" " , 1:"@" , 2:"O"}

device = t.device("mps" if t.mps.is_available() else "cpu")

def load_network(type):
    if type == "DenseModel":
        net = mnn.myDenseNetwork(mnn.DIM_IN)
        filename = "abalone_network.pt"
        path = pathlib.Path(FOLDERPATH) / filename
        net.load_state_dict(t.load(path, map_location="cpu"))
        net.to(mnn.device)
        net.eval()
        return net
    if type == "SmallModel":
        net = mnn.SmallDenseNetwork(mnn.DIM_IN)
        filename = "abalone_network_small.pt"
        path = pathlib.Path(FOLDERPATH) / filename
        net.load_state_dict(t.load(path, map_location="cpu"))
        net.to(mnn.device)
        net.eval()
        return net
    return None 



def nn_play_move(board , net , player):
    moves , afters , states , q_values = mnn.evaluate_moves(net, board, player)
    idx = int(np.argmax(q_values))
    return afters[idx]

def print_state(board):
    for i in range(len(board)):
        line = f"r={i-4:2d} " + "  " * i
        qs    = "  q: " + "  " * i 
        for j in range(len(board)):
            if gm.on_board(i , j ):
                line = line + " " + SYMBOLS[board[i,j]] + " "
                qs = qs + f"{j - 4:>2}" + " " 
            else:
                line = line + "   "
                qs = qs + "   "
        print(line)
        print(qs)

def getmove():
    print( "What move would you like to make? type _ _ for (q , r) position, and __ for the  direction ( E , W , SW ,NW , SE , NE) for example 4 -1 E")
    print( "if you want to make a broadside move: type _ _ for (q , r) position, __ for the direction ( E , W , SW ,NW , SE , NE), _ for the length and __for the direction of the line (E , NE , SE) ")
    text = input(" Your move: ")
    move = text.strip().upper().split()
    try:
        if len(move) == 3:
            q, r = int(move[0]), int(move[1])
            d = DIRS[move[2]]
            return ((q, r), d) 
        if len(move) == 5:
                q, r = int(move[0]), int(move[1])
                d = DIRS[move[2]]
                l = int(move[3])
                bdir = DIRS[move[4]]
                return ((q, r), d , l , bdir) 
    except (ValueError, IndexError, KeyError):
        pass 
    return None


def play_game(net):
    board = gm.starting_pos()
    i = 0
    stop = False
    player = 1
    while not stop:
        if player == BOT:
            board = nn_play_move(board , net , player)
        if player == HUMAN:
            print_state(board)
            move = None
            while move is None:
                move = getmove()
                if move is None:
                    print("plese input a proper move")
                    continue
                else:
                    (q, r) = move[0]
                    if board[r + 4, q + 4] != HUMAN:
                        print("That's not your marble.")
                        move = None
                        continue


            if len(move ) == 2:
                board = gm.move(board , move[0] , move[1])
            if len(move ) == 4:
                board = gm.move_broadside(board , move[0] , move[1], move[2] , move[3])

        if mnn.lost(board, 1) >= 6:
            winner = 2
            return winner , i + 1
        elif mnn.lost(board, 2) >= 6:
            winner = 1
            return winner , i + 1
        player = 3 - player
        i = i + 1
    return 0, i + 1

if __name__ == "__main__":
    net = load_network(MODELINUSE)
    winner, moves = play_game(net)
    print("player " , winner , "won")








    


    



        
        









    

    