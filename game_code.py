import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon, Circle

#every position in game is going to be ( arr9x9 ) in axial coords  where 0 is empty, 1 is player one , 2 is player tow

possible_dirs = [(0,0,1) , (0,0, -1) , (0,1,0) , (0,-1,0) , (1,0,0) , (-1, 0 ,0 )]
line_axes = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]


def distance_from_center(i , j):
    return np.max( np.abs( [ i - 4 , j - 4 ,  8 - j - i ]))

def on_board(i, j):
    return distance_from_center(i, j) <= 4

def step(i, j, d):
    #one step from cell i, j in direction d = (q, r, s)
    q, r, s = d
    if q != 0:
        return i + q, j
    if r != 0:
        return i, j + r
    return i - s, j + s

def generate_mask():
    board = np.zeros((9,9) , dtype=np.uint8)
    for i in range(len(board)):
        for j in range(len(board)):
            if distance_from_center(i , j ) <= 4:
                board[i , j] = 1
    return board

def starting_pos():
    board = np.zeros((9,9) , dtype=np.uint8)
    board[0 , :] = [ 1 for n in range(9)]
    board[1 , :] = [ 1 for n in range(9)]
    board[2, 4:7] = [ 1 for i in range(3)]
    board[6, 2:5] = [ 2 for i in range(3)]
    board[7 , : ] = [ 2 for n in range(9)]
    board[8 , : ] = [ 2 for n in range(9)]
    return  np.multiply(board , generate_mask())

def move_one_ball_to_empty(board, pos , dir):
    # pos is a tuple (q , r) where q , r in [ - 4 , ... , + 4]
    # dir = (q , r , s) where it moves and by how much  # (0 , 0 , -1) moves on the axis s by -1 
    # it only takes one non zero direction
    x , y = pos
    q , r , s = dir
    i = y + 4
    j = x + 4
    temp = board[i, j]
    if q != 0:
        new_i, new_j = i + q, j
    elif r != 0:
        new_i, new_j = i, j + r
    else:
        new_i, new_j = i - s, j + s

    board[i, j] = 0                    
    if on_board(new_i, new_j):
        board[new_i, new_j] = temp 
    return board

def is_move_allowed(board, pos , dir):
    # pos is position in axial coords (q,r) where q , r in [ - 4 , ... , + 4]
    # dir is a tuple ( q , r, s) only between -1 , 0 , 1 
    x , y = pos
    q , r , s = dir
    i = y + 4
    j = x + 4
    line = []
    if not on_board(i, j) or board[i,j] == 0 or np.sum(np.abs([q,r,s])) == 0: 
        return False
    if q:
        idx = 0
        while on_board(i + idx, j):
            line.append(board[idx + i, j])
            idx += q
    if r:
        idx = 0
        while on_board(i, j + idx):
            line.append(board[i , j + idx])
            idx += r
    if s:
        idx = 0
        while on_board(i - idx, j + idx):
            line.append(board[i - idx , j + idx])
            idx += s
    player = int(line[0])
    balls = [0,0]
    alt = 0
    for k in range(len(line)):
        if line[k] == 0:
            return True
        balls[int(line[k] - 1) % 2] += 1
        if (line[k] != player and alt == 0) or (line[k] == player and alt == 1 ):
            alt += 1
        if balls[0] > 3 or balls[1] > 3 or balls[player % 2] > 2 or alt == 2 or balls[0] == balls[1]:
            return False
    return alt == 1     

def is_move_allowed_broadside(board, pos , dir , length , dirbroad ):
    # pos is position in axial coords (q,r) where q , r in [ - 4 , ... , + 4]
    # dir is a tuple ( q , r, s) only between -1 , 0 , 1 
    x , y = pos
    i = y + 4
    j = x + 4
    if length not in (2, 3):
        return False
    for a, b in zip(dir, dirbroad):
        if a != 0 and b != 0:
            return False 
    if not on_board(i, j):
        return False
    player = board[i, j]
    if player == 0:
        return False
    our_line = []
    ci, cj = i, j
    for k in range(length):
        if not on_board(ci, cj) or board[ci, cj] != player:
            return False
        our_line.append((ci, cj))
        ci, cj = step(ci, cj, dirbroad)
    for ci, cj in our_line:
        ni, nj = step(ci, cj, dir)
        if not on_board(ni, nj) or board[ni, nj] != 0:
            return False
    return True

def show_pos(board):
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    for r in range(-4, 5):
        for q in range(-4, 5):
            s = -q - r
            if max(abs(q), abs(r), abs(s)) > 4:
                continue
            x = np.sqrt(3) * (q + r / 2)
            y = -1.5 * r
            ax.add_patch(RegularPolygon((x, y), numVertices=6, radius=1))
            value = board[r + 4, q + 4]
            if value == 1:
                ax.add_patch(Circle((x, y), 0.75, facecolor="black"))
            elif value == 2:
                ax.add_patch(Circle((x, y), 0.75, facecolor="white"))

    plt.show()

def count_score(board):
    return 14 - np.sum((board  == 1).astype(np.int32)) , 14 - np.sum((board == 2).astype(np.int32))

def move(board, pos , dir ):
    x , y = pos
    q , r , s = dir
    i = y + 4
    j = x + 4
    line = []
    positions = []
    if q:
        idx = 0
        while on_board(i + idx, j):
            line.append(board[idx + i, j])
            positions.append( ( j - 4  , idx + i - 4 ) )
            idx += q
    if r:
        idx = 0
        while on_board(i, j + idx): 
            line.append(board[i , j + idx])
            positions.append( ( j + idx - 4, i  - 4 ) )
            idx += r
    if s:
        idx = 0
        while on_board(i - idx, j + idx):
            line.append(board[i - idx , j + idx])
            positions.append( ( j + idx - 4 , i - idx - 4 ))
            idx += s
    player = int(line[0])
    if player == 0:
        return board
    balls = [0,0]
    alt = 0
    for k in range(len(line)):
        if line[k] == 0:
            for l in range(k , 0 , -1):
                board = move_one_ball_to_empty(board, positions[ l - 1] , dir)
            return board
        balls[int(line[k] - 1) % 2] += 1
        if (line[k] != player and alt == 0) or (line[k] == player and alt == 1 ):
            alt += 1
        if balls[0] > 3 or balls[1] > 3 or balls[player % 2] > 2 or alt == 2 or balls[0] == balls[1]:
            return board
    if alt == 0:
        return board
    for l in range(len(line) , 0 , -1):
        board = move_one_ball_to_empty(board, positions[l - 1] , dir)
    return board

def move_broadside(board, pos , dir , length , dirbroad ):
    if not is_move_allowed_broadside(board, pos, dir, length, dirbroad):
        return board
    x , y = pos
    i = y + 4
    j = x + 4
    our_line = []
    ci, cj = i, j
    for k in range(length):
        our_line.append((ci, cj))
        ci, cj = step(ci, cj, dirbroad)
    for ci, cj in our_line:
        nx , ny = cj - 4 , ci - 4
        move_one_ball_to_empty(board, (nx , ny) , dir)
    return board
    
def find_all_moves(board, player):
    normal_moves = []
    broadside_moves = []
    for x in range(-4 , 5):
        for y in range(-4 , 5 ):
            if not on_board(y + 4, x + 4) or board[y + 4, x + 4] != player:
                continue
            for poss_dir in possible_dirs:
                if is_move_allowed(board , (x,y) , poss_dir) :
                    normal_moves.append( (  (x,y) , poss_dir) )
            for poss_dir in possible_dirs:
                for poss_broad_dir in line_axes:
                    if is_move_allowed_broadside(board , (x,y) , poss_dir , 2 , poss_broad_dir):
                        broadside_moves.append( ( (x,y) , poss_dir ,2 , poss_broad_dir ) )
                    if is_move_allowed_broadside(board , (x,y) , poss_dir , 3 , poss_broad_dir):
                        broadside_moves.append( ( (x,y) , poss_dir , 3 , poss_broad_dir ) )
    return normal_moves , broadside_moves

def board_to_vec(board):
    res = []
    for i in range(len(board)):
        for j in range(len(board)):
            if on_board(i , j):
                res.append(board[i,j])
    return res

def vec_to_board(vec):
    board = np.zeros((9,9))
    board[0,4:9] = vec[:5]
    board[1,3:9] = vec[5:11]
    board[2,2:9] = vec[11:18]
    board[3,1:9] = vec[18:26]
    board[4, :9] = vec[26:35]
    board[5, :8] = vec[35:43]
    board[6, :7] = vec[43:50]
    board[7, :6] = vec[50: 56]
    board[8, :5] = vec[56:]
    return board


    



    
    




