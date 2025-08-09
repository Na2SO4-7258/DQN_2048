import torch.nn as nn
import torch
import random
import json
import torch.nn.functional as F

class Dqnnet(torch.nn.Module):
    def __init__(self):
        super(Dqnnet, self).__init__()
        self.conv1 = nn.Conv2d(1, 12, 3, padding=1)  
        self.conv2 = nn.Conv2d(12, 24, 3, padding=1)  
        self.conv3 = nn.Conv2d(24, 36, 3, padding=1)  
        self.fc1 = nn.Linear(4*4*36, 128)
        self.fc2 = nn.Linear(128, 128)
        self.value = nn.Linear(128,1)
        self.adven = nn.Linear(128,4)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))      
        x = F.relu(self.conv3(x))            
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        v = self.value(x)
        a = self.adven(x)

        q = v + (a - a.mean(dim=1, keepdim=True)) 

        return q

    
class Player:
    buffer_size = 500000

    def __init__(self):
        self.model = Dqnnet()
        self.target_model = Dqnnet()
        self.buffer = []
        self.criterion = torch.nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), 0.0003)
        path = "data/d1.json"
        try:
            with open(path, "r", encoding="utf-8") as f:
                self.buffer = json.load(f)
                if(len(self.buffer) >= self.buffer_size):
                    self.buffer = self.buffer[0:self.buffer_size]
            self.buffer_p = len(self.buffer)
        except:
            self.buffer = []
            self.buffer_p = 0

        try:
            self.model.load_state_dict(torch.load("model.pth"))
            print("模型加载成功")
        except Exception as e:
            print("模型未加载，原因：", e)
        

    def get_action(self,state,exrate=0):
        if random.random() < exrate:
            return int(random.random()*4)

        value = self.model(state)
        index = torch.argmax(value)
        return index.item()

    def buffer_add(self,data):
        if len(self.buffer) < self.buffer_size:
            self.buffer.append(data)
        else:
            self.buffer[self.buffer_p % self.buffer_size] = data
            self.buffer_p = (self.buffer_p + 1) % self.buffer_size


    def train(self, epochs):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
        self.model.to(device)
        self.target_model.to(device)
        
        for epoch in range(epochs):
            if epoch % 200 == 0: 
                self.target_model.load_state_dict(self.model.state_dict())
    
            batch = random.sample(self.buffer, min(128, len(self.buffer)))

            # times = int(random.random() * 4)
            states = torch.stack([torch.tensor(data["last_state"], dtype=torch.float32).view(1, 4, 4) 
                                for data in batch]).to(device)
            # states = torch.rot90(states, k=times, dims=[2, 3])
            next_states = torch.stack([torch.tensor(data["state"], dtype=torch.float32).view(1, 4, 4) 
                                    for data in batch]).to(device)
            # next_states = torch.rot90(next_states, k=times, dims=[2, 3])
            actions = torch.tensor([data["action"] for data in batch], 
                                dtype=torch.long).to(device)
            # actions = (actions - times) % 4
            rewards = torch.tensor([data["reward"] for data in batch], 
                                dtype=torch.float32).to(device)
            
            current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            
            with torch.no_grad():
                next_q_values = self.target_model(next_states)
                max_next_q, _ = next_q_values.max(dim=1)
                target_q = rewards + 0.9 * max_next_q

            loss = self.criterion(current_q, target_q)
        
            if epoch % 200 == 0:
                print(f"Epoch: {epoch}, Loss: {loss.item():.8f}")
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.model.to("cpu")
        torch.save(self.model.state_dict(), "model.pth")
        print("模型已保存")

if __name__ == "__main__":
    p = Player()
    p.train(10000)