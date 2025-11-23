# %%
import pandas as pd
import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F

# %%
raw_df = pd.read_csv('self_driving_data.csv')
raw_df.head(10)
import numpy as np

# 1. Define exactly how many you want to remove
N_TO_REMOVE = 1202  # <--- Put your exact number here

# 2. Get the index locations of all the "1"s
ones_indices = raw_df[raw_df['Action'] == 0].index

# 3. Randomly pick 'N' of these indices to drop
# 'replace=False' ensures we don't pick the same row twice
drop_indices = np.random.choice(ones_indices, N_TO_REMOVE, replace=False)

# 4. Drop them from the main dataframe
df = raw_df.drop(drop_indices)

# 5. Critical: Reset the index so PyTorch doesn't crash later
df = df.reset_index(drop=True)

print(f"Removed {len(drop_indices)} rows. New size: {len(df)}")

# %%
class Self_Driving(nn.Module):
    def __init__(self, infeatuers=6,h1=12,h2=8,outfeature=3):
        super().__init__()

        self.fc1 = nn.Linear(infeatuers,h1)
        self.fc2 = nn.Linear(h1,h2)
        self.out = nn.Linear(h2,outfeature)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        return x

# %%
torch.manual_seed(35)
model = Self_Driving()

# %%
X = df.drop('Action', axis=1)
Y = df.Action
Y = Y + 1
X = X.values
Y = Y.values


# %%
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(X,Y, train_size=0.7, random_state=35)
x_train = torch.FloatTensor(x_train)
x_test = torch.FloatTensor(x_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# %%
criteria = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.01)

# %%
epochs = 20000
losses = []

for i in range(epochs):
    optimizer.zero_grad()

    y_pred = model.forward(x_train)

    loss = criteria(y_pred, y_train)

    losses.append(loss.detach().numpy())

    if i%100==0:
        print(f"Epoch: {i} and loss : {loss}")

    loss.backward()
    optimizer.step()

# %%
import matplotlib.pyplot as plt
plt.plot(range(epochs), losses)
plt.show()

# %%
zero, one, two = 0,0,0
for i in Y:
    if i==0:
        zero+=1
    elif i==1:
        one+=1
    else:
        two+=1
print(f"Zero:{zero}  Ones:{one}  Two:{two}")

# %%
with torch.no_grad():
    y_eval = model.forward(x_test)
    loss = criteria(y_eval, y_test)
loss

# %%
model.eval()
correct = 0
zero,one,two = 0,0,0
print(f"SN  .)  \t0 \t1\t2 ")
with torch.no_grad():

    for i, data in enumerate(x_test):
        y_val = model.forward(data)


        print(f"{i+1}  .)  {str(y_val)} \t {y_test[i]} ")
        if np.argmax(y_val.numpy())==y_test[i]:
            correct+=1
            if y_test[i]==0:
                zero+=1
            elif y_test[i]==1:
                one+=1
            else:
                two+=1

print(f"Number of correct predictions {correct}\n Accuracy: {(correct/(len(x_test)))*100}%")
print(f"Zero:{zero}, {(zero/len(x_test))*100}  Ones:{one}, {(one/len(x_test))*100}  Two:{two}, {(two/len(x_test))*100}")

# %%
torch.save(model.state_dict(),'self_driving.pt')


# %%



