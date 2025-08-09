from Game import Game
from net import Player
import json

p = Player()
acts = {"w":0,"d":1,"s":2,"a":3}
fp = "data/d1.json"
exrate = 0.5
data = []

def one_game():
    global exrate

    game = Game()
    game.random_add()
    reward,last_state = 0,game.get_state()
    while game.check_end():
        
        exrate = 0.01 if game.max >= 1024 else 0.005

        state = game.get_state()
        act = p.get_action(state,exrate)
        reward = game.action(act)
        game.random_add()

        data = {
            "last_state":last_state.tolist(),
            "state":game.get_state().tolist(),
            "action":act,
            "reward":reward
        }
        p.buffer_add(data)
        last_state = game.get_state()

    return game.get_max()


if __name__ == "__main__":
    dic = {128:0,256:0,512:0,1024:0,2048:0}
    for i in range(1,100001):

        max_value = one_game()

        print(f"第{i}局,最大值:{max_value}")
        for key in dic.keys():
            if max_value >= key:
                dic[key] += 1

        exrate -= 0.002
        exrate = max(0.05,exrate)
        if i % 10 == 0 and i > 10:
            for key in dic.keys():
                print(f"{key} : {dic[key]/i:.4f}   ",end='')
            print()
            p.train(2000)

        if i % 1000 == 0:
            with open(fp, "w", encoding="utf-8") as f:
                json.dump(p.buffer, f, ensure_ascii=False, indent=4)
