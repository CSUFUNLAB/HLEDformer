import torch
import math
import torch.nn.functional as F
import torch.nn as nn
from .similar_utils import *
#from copy import deepcopy
from .losses import mape_loss, mase_loss, smape_loss

loss_dict = {
    "l1": nn.L1Loss(),
    "smooth_l1": nn.SmoothL1Loss(),
    "ce": nn.CrossEntropyLoss(),
    "mse": nn.MSELoss(),
    "smape": smape_loss(),
    "mape": mape_loss(),
    "mase": mase_loss()
}

class moving_avg(nn.Module):
    #Moving average block to highlight the trend of time series
    def __init__(self, kernel_size, stride=1):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, self.kernel_size - 1-math.floor((self.kernel_size - 1) // 2), 1)
        end = x[:, -1:, :].repeat(1, math.floor((self.kernel_size - 1) // 2), 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class series_decomp(nn.Module):
    #Series decomposition block
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class series_decomp_multi(nn.Module):
    #Series decomposition block multi-scale
    def __init__(self, kernel_size):
        super(series_decomp_multi, self).__init__()
        self.moving_avg = [moving_avg(kernel, stride=1) for kernel in kernel_size]
        self.layer = torch.nn.Linear(1, len(kernel_size))

    def forward(self, x):
        moving_mean=[]
        for func in self.moving_avg:
            moving_avg = func(x)
            moving_mean.append(moving_avg.unsqueeze(-1))
        moving_mean=torch.cat(moving_mean,dim=-1)
        moving_mean = torch.sum(moving_mean*nn.Softmax(-1)(self.layer(x.unsqueeze(-1))),dim=-1)
        res = x - moving_mean
        return res, moving_mean
        
class EMA(nn.Module):
    """
    Exponential Moving Average (EMA) block to highlight the trend of time series
    """
    def __init__(self, alpha):
        super(EMA, self).__init__()
        # self.alpha = nn.Parameter(alpha)    # Learnable alpha
        self.alpha = alpha

    # Optimized implementation with O(1) time complexity
    def forward(self, x):
        # x: [Batch, Input, Channel]
        # self.alpha.data.clamp_(0, 1)        # Clamp learnable alpha to [0, 1]
        _, t, _ = x.shape
        powers = torch.flip(torch.arange(t, dtype=torch.double), dims=(0,))
        weights = torch.pow((1 - self.alpha), powers).to('cuda')
        divisor = weights.clone()
        weights[1:] = weights[1:] * self.alpha
        weights = weights.reshape(1, t, 1)
        divisor = divisor.reshape(1, t, 1)
        x = torch.cumsum(x * weights, dim=1)
        x = torch.div(x, divisor)
        return x.to(torch.float32)
        
class DEMA(nn.Module):
    """
    Double Exponential Moving Average (DEMA) block to highlight the trend of time series
    """
    def __init__(self, alpha, beta):
        super(DEMA, self).__init__()
        # self.alpha = nn.Parameter(alpha)    # Learnable alpha
        # self.beta = nn.Parameter(beta)      # Learnable beta
        self.alpha = alpha #.to(device='cuda')
        self.beta = beta
        #self.alpha = nn.Parameter(torch.tensor(alpha))
        #self.beta  = nn.Parameter(torch.tensor(beta))

    def forward(self, x):
        #self.alpha.data.clamp_(0, 1)        # Clamp learnable alpha to [0, 1]
        #self.beta.data.clamp_(0, 1)         # Clamp learnable beta to [0, 1]
        s_prev = x[:, 0, :]
        b = x[:, 1, :] - s_prev
        res = [s_prev.unsqueeze(1)]
        for t in range(1, x.shape[1]):
            xt = x[:, t, :]
            s = self.alpha * xt + (1 - self.alpha) * (s_prev + b)
            b = self.beta * (s - s_prev) + (1 - self.beta) * b
            s_prev = s
            res.append(s.unsqueeze(1))
        return torch.cat(res, dim=1)
       
class DECOMP(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, alpha):
        super(DECOMP, self).__init__()
        self.ma = EMA(alpha)
        #self.ma = DEMA(alpha, beta)

    def forward(self, x):
        moving_average = self.ma(x)
        res = x - moving_average
        return res, moving_average

#class series_decomp_multi(nn.Module):
    #Series decomposition block

#    def __init__(self, kernel_size):
#        super(series_decomp_multi, self).__init__()
#        self.kernel_size = kernel_size
#        self.moving_avg = [moving_avg(kernel, stride=1) for kernel in kernel_size]

#    def forward(self, x):
#        moving_mean = []
#        res = []
#        for func in self.moving_avg:
#            moving_avg = func(x)
#            moving_mean.append(moving_avg)
#            sea = x - moving_avg
#            res.append(sea)

#        sea = sum(res) / len(res)
#        moving_mean = sum(moving_mean) / len(moving_mean)
#        return sea, moving_mean

class cmLoss(nn.Module):
    def __init__(self, task_loss, multiscale_loss, task_name, task_w=1.0, multiscale_task_w=1.0):
        super(cmLoss, self).__init__()
        self.task_w = task_w
        self.multiscale_task_w = multiscale_task_w

        self.task_loss = loss_dict[task_loss]
        self.task_l1_loss = loss_dict['l1']
        self.multiscale_task_loss = loss_dict[multiscale_loss]
        
        self.task_name = task_name

        self.true_decomp1 = series_decomp(kernel_size=8)
        
        self.true_decomp2 = series_decomp(kernel_size=4)

    @staticmethod
    def multiscale_task_loss_function(self, outputs_time, batch_y, decomp):
    
        pred_resid, pred_trend = decomp(outputs_time)
        
        with torch.no_grad():
          true_resid, true_trend = decomp(batch_y)
        #true_resid, true_trend = decomp(batch_y)

        trend_loss = self.multiscale_task_loss(pred_trend, true_trend)
        resid_loss = self.multiscale_task_loss(pred_resid, true_resid)

        multiscale_task_loss = trend_loss + resid_loss
        
        return multiscale_task_loss

    def forward(self, outputs, batch_y, in_sample=None, freq_map=None, batch_y_mark=None):
        #print(outputs.dtype, batch_y.dtype)
        outputs_time = outputs

        batch_y = batch_y.to(outputs_time.device)
        # supervised task loss 
        if self.task_name == "long_term_forecast":
            task_loss = self.task_loss(outputs_time, batch_y) + self.task_l1_loss(outputs_time, batch_y) #+ 0.05 * self.sm_loss(outputs_time, batch_y)
            #task_loss = self.task_loss(outputs_time, batch_y)
        elif self.task_name == "short_term_forecast":
            task_loss = self.task_loss(in_sample, freq_map, outputs_time, batch_y, batch_y_mark)  + self.task_l1_loss(in_sample, freq_map, outputs_time, batch_y, batch_y_mark) #+ 0.05 * self.sm_loss(in_sample, freq_map, outputs_time, batch_y, batch_y_mark)
            
        # mid_task_loss
        multiscale_task_loss = self.multiscale_task_loss_function(self, outputs_time=outputs_time, batch_y=batch_y, decomp=self.true_decomp1)
        multiscale_task_loss1 = self.multiscale_task_loss_function(self, outputs_time=outputs_time, batch_y=batch_y, decomp=self.true_decomp2)
        
        #ours
        loss_freq = torch.fft.rfft(outputs_time, dim=1) - torch.fft.rfft(batch_y, dim=1)
        out_freq_loss = loss_freq.abs().mean()
        
        total_loss = self.task_w * task_loss + multiscale_task_loss + 0.2 * out_freq_loss + multiscale_task_loss1

        return total_loss
