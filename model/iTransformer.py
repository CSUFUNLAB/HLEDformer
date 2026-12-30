import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted 
import numpy as np
#from model.RevIN import RevIN
from model.DAIN import DAIN
#from model.ATRevIN import AdaptiveRevIN
#from model.NDAIN import NDAIN
#from layers.Date2Vec import Date2Vec_Fourier
#from torch.nn.utils import weight_norm
#from fast_pytorch_kmeans import KMeans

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

#class DecompositionLayer(nn.Module):
#    def __init__(self, kernel_size):
#        super(DecompositionLayer, self).__init__()
#        self.moving_avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=kernel_size//2)

#    def forward(self, x):
#        trend = self.moving_avg(x.permute(0, 2, 1))  # Apply moving average to get trend
#        trend = trend.permute(0, 2, 1)  # Permute back to original shape
#        seasonality = x - trend  # Residual component (could be seasonality or noise)
#        return trend, seasonality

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

class WeakResMLP(nn.Module):
    def __init__(self, in_len, out_len, enc_in, tau=4): #ETTm2-2-trying Weather-2 traffic-4
        super(WeakResMLP, self).__init__()
        cof = int(np.ceil(np.sqrt(enc_in) / tau))
        hid = in_len * cof * 2               #n3=2L*cof nn.Tanh(),
        self.net = nn.Sequential(
            nn.Linear(in_len, hid),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(hid, hid*2),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(hid*2, out_len)
        )
        self.scale = nn.Parameter(torch.ones(out_len))
        self.shift = nn.Parameter(torch.zeros(out_len))
    def forward(self, x):          # [B,N,L]
        return self.net(x) * self.scale + self.shift    # [B,N,P]
        
class TrendMLP(nn.Module):
    def __init__(self, seq_len, pred_len): #nn.GELU(),
        super(TrendMLP,self).__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, seq_len*2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(seq_len*2, seq_len*4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(seq_len*4, pred_len)
        )
        self.scale = nn.Parameter(torch.ones(pred_len))
        self.shift = nn.Parameter(torch.zeros(pred_len))
        #for m in self.net:
        #    if isinstance(m, nn.Linear):
        #        nn.init.xavier_uniform_(m.weight)
        #        nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x) * self.scale + self.shift
        
class SkipMLP(nn.Module):
    def __init__(self, starGELU, seq_len, pred_len):
        super(SkipMLP,self).__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, seq_len*2),
            starGELU,
            nn.Dropout(0.2),
            nn.Linear(seq_len*2, seq_len*4),
            starGELU,
            nn.Dropout(0.2),
            nn.Linear(seq_len*4, pred_len)
        )
        self.scale = nn.Parameter(torch.ones(pred_len))
        self.shift = nn.Parameter(torch.zeros(pred_len))
        #for m in self.net:
        #    if isinstance(m, nn.Linear):
        #        nn.init.xavier_uniform_(m.weight)
        #        nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x) * self.scale + self.shift

class GEIA(nn.Module):
    def __init__(self, n_vars: int):
        super(GEIA, self).__init__()
        self.channels = n_vars
    
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.channels * 2, self.channels),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(self.channels, self.channels * 2)
        )
        for layer in self.gate_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, y1, y2):
        gates = self.gate_mlp(torch.cat([y1, y2], dim=-1))
        gates = gates.reshape(*gates.shape[:-1], 2, self.channels)
        fusion_weights = F.softmax(gates, dim=-2)
        x = 2 *(fusion_weights[..., 0, :] * y1 + fusion_weights[..., 1, :] * y2)
        return x

class EIA(nn.Module):
    #Energy-Invariant Attention
    def __init__(self, n_vars: int):
        super(EIA, self).__init__()
        
        self.gate = nn.Sequential(
            nn.Linear(n_vars * 2, n_vars),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(n_vars, n_vars),
            nn.Dropout(0.2),
            nn.Sigmoid()
        )
        
        #self.gamma = nn.Parameter(torch.tensor(2.0))
        
        for layer in self.gate:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        
        #self.scale = nn.Parameter(torch.tensor(2.0)) #2.0 1.0 1.2 1.1
        #self.scale = nn.Parameter(torch.ones(1, 1, n_vars))
        #self.scale = nn.Parameter(torch.full((1,1,n_vars), 2.0))

    def forward(self, y1, y2):
        # y1/y2: [B,P,N]
        inp = torch.cat([y1, y2], dim=-1)          # [B,P,2N]
        #inp = inp.transpose(1, 2)
        beta = self.gate(inp)      # [B,P,N]
        #return self.gamma * (beta * y1 + (1-beta) * y2)
        return 2 * (beta * y1 + (1-beta) * y2)

class Model(nn.Module):

    def __init__(self, configs, device):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.d_model = configs.d_model
        #self.cycle_len = configs.cycle
        self.enc_in = configs.enc_in
        self.dain = DAIN(configs.enc_in)

        # Decomposition Layer
        #self.decomposition = series_decomp_multi(kernel_size=[3,5])
        self.decomposition = series_decomp(kernel_size=8)
        self.decomposition1 = series_decomp(kernel_size=4)
        
        self.alpha_res = nn.Parameter(torch.tensor(1.0))
        self.beta_trend = nn.Parameter(torch.tensor(1.0))
        
        self.weak_res_mlp = WeakResMLP(self.seq_len, self.pred_len, self.enc_in)
        
        self._alpha = nn.Parameter(torch.zeros(1, 1, self.enc_in))
        
        self.trend_proj = TrendMLP(configs.seq_len, configs.pred_len)

        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation #configs.activation self.Stargelu
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        
        # Decoder
        #if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
        self.projector = nn.Linear(configs.d_model, configs.pred_len)
        
        self.fuser = EIA(configs.enc_in)
    
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            x_enc = self.dain(x_enc, 'norm')
        else:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev
            #x_enc = self.revin(x_enc, 'norm')
        
        res, trend = self.decomposition(x_enc)
        res1, trend1 = self.decomposition1(x_enc)
        
        res = res + self.alpha_res * res1

        trend = trend + self.beta_trend * trend1

        B, L, N = res.shape
        enc_out = self.enc_embedding(res, x_mark_enc)
        
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        
        res_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N]
        #print(res_out.shape) #torch.Size([32, 96, 7])
        weak_res_out = self.weak_res_mlp(res.permute(0, 2, 1)).permute(0, 2, 1)
        #print(weak_res_out.shape) # 32,96,7

        res_out = res_out + self._alpha * weak_res_out
        trend_out = self.trend_proj(trend.permute(0, 2, 1)).permute(0, 2, 1)

        dec_out = self.fuser(res_out, trend_out)   # [B,P,N]
        #print(dec_out.shape,self.input_projection(x_enc.permute(0, 2, 1)).permute(0, 2, 1).shape) #32, 96, 7

        if self.use_norm:
            dec_out = self.dain(dec_out, 'denorm')
        else:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            #dec_out = self.revin(dec_out, 'denorm')
        #print('2:',dec_out.shape)
        return dec_out, attns

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        
        #B, L, C = x_enc.shape
        #x_cluster = x_enc.permute(2, 0, 1).view(C, B * L)
        
        #if self.clusters is None:
        #    self.clusters = self.kmeans.fit_predict(x_cluster)

        dec_out, attns = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        
        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
            