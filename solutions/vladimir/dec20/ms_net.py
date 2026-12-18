import torch
from torch import nn

class Net17(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.key=key
        self.input=nn.Linear(6,32)
        if key in ("CNN","TCN"):
            self.blocks=nn.ModuleList([nn.Sequential(nn.Conv1d(32,32,3,dilation=d,padding=d),
                                      nn.BatchNorm1d(32),nn.GELU())
                                      for d in ([1,1,1] if key=="CNN" else [1,2,4,8,16])])
        elif key=="GRU":
            self.rnn=nn.GRU(32,32,batch_first=True)
        else:
            self.pos=nn.Parameter(torch.randn(1,64,32)*.02)
            self.encoder=nn.TransformerEncoderLayer(32,4,64,.1,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,3))
    def forward(self,x):
        z=self.input(x)
        if self.key in ("CNN","TCN"):
            z=z.transpose(1,2)
            for block in self.blocks:
                z=z+block(z)
            z=z.transpose(1,2)
        elif self.key=="GRU":
            z,_=self.rnn(z)
        else:
            z=self.encoder(z+self.pos)
        return self.head(torch.cat([z[:,-1],z[:,-2],z.mean(1)],1))

nets17=["CNN","TCN","GRU","Transformer"]
