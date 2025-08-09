import pygame
from Game import Game
from net import Player
import time

game = Game()
p = Player()

pygame.init()
screen = pygame.display.set_mode((500, 400))
pygame.display.set_caption("DQN2048")

def wait_for_click():
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                return
        clock.tick(60)  

while True:
    game.draw(screen,p.model)
    pygame.display.flip()

    game.random_add()
    game.random_add()
    game.draw(screen)
    pygame.display.flip()

    while game.check_end():
            act = p.get_action(game.get_state())
            reward = game.action(act)
            if not game.random_add():
                 break
            game.draw(screen,p.model)
            time.sleep(0.0005)
            pygame.display.flip()

    wait_for_click()
    game = Game()
