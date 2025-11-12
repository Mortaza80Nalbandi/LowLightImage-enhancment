import math

import matplotlib.pyplot as plt
import torch
from Networks import PAIRLIE
from torch import nn
import torch.optim as optim
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import os
from tqdm import tqdm

class mydata(Dataset):
    def __init__(self,pair1,pair2):
        self.pair1 = pair1
        self.pair2 = pair2
    def __len__(self):
        return len(self.pair1)

    def __getitem__(self, index):
        img = self.pair1.__getitem__(index)
        target= self.pair2.__getitem__(index)
        return img, target
    def explain(self):
        print("First : ",len(self.pair1))
        print("Second : ",len(self.pair2))
        #print(self.pair1.__getitem__(0))
        #print(self.pair2.__getitem__(0))
def get_data():
    dirs = os.listdir("PairLIE/PairLIE-training-dataset")
    First_Pairs = []
    Seccond_Pairs = []
    transform = transforms.Compose([
        transforms.RandomCrop((128, 128)),
        transforms.ToTensor()
    ])
    for dir in dirs:
        imgs = os.listdir("PairLIE/PairLIE-training-dataset/"+dir)
        for i in range(len(imgs)):
            for j in range(i+1,len(imgs)):
                First_Pairs.append(transform(Image.open(os.path.join("PairLIE/PairLIE-training-dataset/"+dir+"/"+imgs[i]))))
                Seccond_Pairs.append(transform(Image.open(os.path.join("PairLIE/PairLIE-training-dataset/"+dir+"/"+imgs[j]))))

    dataset = mydata(First_Pairs,Seccond_Pairs)
    dataset.explain()
    return dataset
class Losses:
    def __init__(self):
        self.w0 = 500
        self.w1 = 1
        self.w2 = 1
    def projection_loss(self,Input,p):
        return nn.MSELoss()(Input,p)
    def Reflectance_loss(self,R1,R2):
        return nn.MSELoss()(R1,R2)

    def gradient(self,img):
        height = img.size(2)
        width = img.size(3)
        gradient_h = (img[:, :, 2:, :] - img[:, :, :height - 2, :]).abs()
        gradient_w = (img[:, :, :, 2:] - img[:, :, :, :width - 2]).abs()
        return gradient_h, gradient_w

    def Retinex_loss(self,L1, R1, im1, X1):
        max_rgb1, _ = torch.max(im1, 1)
        max_rgb1 = max_rgb1.unsqueeze(1)
        loss1 = torch.nn.MSELoss()(L1 * R1, X1) + torch.nn.MSELoss()(R1, X1 / L1.detach())
        loss2 = torch.nn.MSELoss()(L1, max_rgb1)
        gradient_illu_h, gradient_illu_w = self.gradient(L1)
        loss_h = gradient_illu_h
        loss_w = gradient_illu_w
        loss3 = loss_h.mean() + loss_w.mean()
        return loss1 + loss2 + loss3
    def Loss(self,R1,R2,I,P,L1):
        return self.w0 * self.projection_loss(I,P)+ self.w1 * self.Reflectance_loss(R1,R2) + self.w2 * self.Retinex_loss(L1,R1,I,P)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
def train():
    model = PAIRLIE()
    model.to(device)
    dataset= get_data()
    batch_size=16
    train_loader=DataLoader(dataset, batch_size=batch_size)
    learning_rate = 0.0001
    n_epochs = 400
    valid_loss_min = np.Inf
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    history = {'train': [], 'valid': []}
    Loss = Losses()
    for epoch in range(n_epochs):
        print(f'Epoch {epoch+1} ...')
        mseTrain = 0
        train_steps = 0
        model.train()
        for data, target in tqdm(train_loader):
            data1, data2 = data.to(device), target.to(device)
            optimizer.zero_grad()
            P1,L1,R1 = model(data1)
            P2,L2,R2 = model(data2)
            loss = Loss.Loss(R1,R2,data1,P1,L1)
            loss.backward()
            optimizer.step()
            train_steps+=1
            mseTrain += loss.item()*data.size(0)
        if mseTrain <= valid_loss_min:
            print('Validation loss decreased ({:.6f} --> {:.6f}). The new model saved.'.format(valid_loss_min, mseTrain))
            torch.save(model.state_dict(), 'PairLIE.pt')
            valid_loss_min = mseTrain
        history['train'].append(mseTrain / train_steps)
        print(f'Epoch {epoch+1}, Average Train MSE: {mseTrain / train_steps}, Average Validation MSE: {mseTrain / train_steps}')
    fig = plt.figure(1, figsize=(10, 5))
    plt.subplot(1, 1, 1)
    plt.plot(history['train_loss'], 'bo-', label='Train')
    plt.plot(history['valid_loss'], 'r--', label='Valid')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()


def test():
    model = PAIRLIE()
    model.to(device)
    dirs = os.listdir("PairLIE/PairLIE-training-dataset")
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    imgs = os.listdir("PairLIE/PairLIE-training-dataset/" + dirs[0])
    img = Image.open(os.path.join("PairLIE/PairLIE-training-dataset/"+dirs[0]+"/"+imgs[0]))
    model.load_state_dict(torch.load('./PairLIE.pt'))
    model.eval()
    plt.imshow(img)
    plt.show()
    P1,L1,R1 = model(transform(img).to(device))
    output = transforms.ToPILImage()(torch.pow(L1.detach().cpu(),0.2)*R1.detach().cpu())
    plt.imshow(output)
    plt.show()
train_mode =False
if train_mode:
    train()
else:
    test()
