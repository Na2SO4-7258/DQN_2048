import random
import torch
import random
import copy
import pygame

class Game():
    vecs = [(-1,0),(0,1),(1,0),(0,-1)]
    LOG2 = {2 ** i: i for i in range(0, 18)}
    pygame.init()
    colors = {
        0: (220, 220, 220),          # 空格 - 深灰（几乎黑）
        2: (255, 255, 255),       # 白
        4: (180, 180, 180),       # 灰
        8: (160, 200, 160),       # 浅绿
        16: (100, 180, 100),      # 亮绿
        32: (160, 190, 220),      # 浅蓝
        64: (100, 160, 220),      # 亮蓝
        128: (190, 170, 220),     # 浅紫
        256: (150, 100, 200),     # 亮紫
        512: (230, 210, 140),     # 浅金
        1024: (255, 215, 0),      # 亮金
        2048: (200, 60, 30),      # 红金
        4096: (160, 40, 20),      # 暗红
    }
    font = pygame.font.Font(None, 36)


    def __init__(self):
        self.max = 0
        self.board = [[0 for _ in range(4)] for _ in range(4)]

    def check_end(self):  # 游戏结束返回False，否则返回True
        for i in range(4):
            for j in range(4):
                if self.board[i][j] == 0:
                    return True
        
        for i in range(4):
            for j in range(4):
                current = self.board[i][j]
               
                if j < 3 and self.board[i][j+1] == current:
                    return True
               
                if i < 3 and self.board[i+1][j] == current:
                    return True
        
        return False  

    def random_add(self):
        out = False
        zero_cell = []
        for i in range(4):
            for j in range(4):
                if self.board[i][j] == 0:
                    out = True
                    zero_cell.append((i,j))
        if not out:
            return False
        
        vec = zero_cell[int(random.random()*len(zero_cell))]
        self.board[vec[0]][vec[1]] = 2
        return True
            
    def action(self, act: int):  # 0上1右2下3左 
        vec = self.vecs[act]
        last_board = copy.deepcopy(self.board)

        rows = range(4)
        cols = range(4)

        if act == 0: 
            rows = range(1, 4)
        elif act == 1:  
            cols = range(2, -1, -1)
        elif act == 2:  
            rows = range(2, -1, -1)
        elif act == 3:  
            cols = range(1, 4)

        reward = 0

        for i in rows:
            for j in cols:
                if self.board[i][j] == 0:
                    continue
                lasti, lastj = i, j
                while True:
                    curi, curj = lasti + vec[0], lastj + vec[1]
                    if not self.legal_index(curi) or not self.legal_index(curj):
                        break
                    if self.board[curi][curj] == 0:
                        self.board[curi][curj] = self.board[lasti][lastj]
                        self.board[lasti][lastj] = 0
                        lasti, lastj = curi, curj
                    elif self.board[curi][curj] == self.board[lasti][lastj]:
                        self.board[curi][curj] *= 2
                        self.board[lasti][lastj] = 0

                        self.max = max(self.max,self.board[curi][curj])

                        if self.board[curi][curj] == 2048:
                            reward += 100
                        elif self.board[curi][curj] == 1024:
                            reward += 50
                        elif self.board[curi][curj] == 512:
                            reward += 10
                        else:
                            reward+=self.LOG2.get(self.board[curi][curj],0)
                        break
                    else:
                        break

        for i in range(4):
            for j in range(4):
                if self.board[i][j] == 0:
                    reward += 0.1

        if act == 1 or act == 2 :
            reward *= 1.5
        if self.board[3][3] == self.max:
            reward *= 1.5
        
        if last_board == self.board:
            reward = -1
        return reward/10

    def check_action_legal(self,act:int):
        vec = self.vecs[act]

        rows = range(4)
        cols = range(4)

        if act == 0: 
            rows = range(1, 4)
        elif act == 1:  
            cols = range(2, -1, -1)
        elif act == 2:  
            rows = range(2, -1, -1)
        elif act == 3:  
            cols = range(1, 4)

        for i in rows:
            for j in cols:
                if self.board[i][j] == 0:
                    continue
                lasti, lastj = i, j
                curi, curj = lasti + vec[0], lastj + vec[1]
                if not self.legal_index(curi) or not self.legal_index(curj):
                    continue
                if self.board[curi][curj] == 0:
                    return True
                elif self.board[curi][curj] == self.board[lasti][lastj]:
                        return True

        return False

    def get_state(self):
        out = torch.zeros((4,4))
        for i in range(4):
            for j in range(4):
                out[i][j] = self.LOG2.get(self.board[i][j],0)
        return out.unsqueeze(0).unsqueeze(0)

    def legal_index(self,index:int):
        return index >= 0 and index < 4

    def get_max(self):
        out = 0
        for i in self.board:
            for j in i:
                out = max(j,out)
        return out

    def __repr__(self):
        out = "\n"
        for i in self.board:
            for j in i:
                out += (str(j) + " ")
            out += '\n'
        return out
    
    def draw(self, screen, model=None):
        for i in range(4):
            for j in range(4):
                pygame.draw.rect(screen, self.colors[self.board[i][j]], (j*100, i*100, 100, 100))
                if self.board[i][j] != 0:
                    text = self.font.render(str(self.board[i][j]), True, (0, 0, 0))
                    text_rect = text.get_rect(center=(j*100 + 50, i*100 + 50))
                    screen.blit(text, text_rect)

        if model is not None:
            state = self.get_state()  
            with torch.no_grad():
                values = model(state)[0]  
            
            action_names = ["w", "d", "s", "a"]
            for i in range(4):
                pygame.draw.rect(screen, (240, 240, 240), (410, i * 100, 90, 100))  
                text = self.font.render(f"{action_names[i]}: {values[i]:.2f}", True, (0, 0, 0))
                text_rect = text.get_rect(center=(455, i*100 + 50))
                screen.blit(text, text_rect)