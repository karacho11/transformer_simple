import argparse
#import os
#import sys
#import shutil
import random
import numpy as np
#import time
import copy
import math
#import pickle
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable


#def OutText(text,opt,screen=True):
#    if screen:
#        print(text)
#    if opt.log_file:
#        outFile = open(opt.log_file,"a+")
#        outFile.write(text+"\n")

BOOST_A_D_ATTENTION = False
BOOST_BIAS = 1.5
        
def read_encode(file_name,vocab,words,corpus,threshold):
    
    wID = len(vocab)
    
    if threshold > -1:
        with open(file_name,'rt') as f:
            for line in f:
                line = line.replace('\n','')
                tokens = line.split(' ')
                for t in tokens:
                    try:
                        elem = words[t]
                    except:
                        elem = [wID,0]
                        vocab.append(t)
                        wID = wID + 1
                    elem[1] = elem[1] + 1
                    words[t] = elem

        temp = words
        words = {}
        vocab = []
        wID = 0
        words['<unk>'] = [wID,100]
        vocab.append('<unk>')
        for t in temp:
            if temp[t][1] >= threshold:
                vocab.append(t)
                wID = wID + 1
                words[t] = [wID,temp[t][1]]
            
                    
    with open(file_name,'rt') as f:
        for line in f:
            line = line.replace('\n','')
            tokens = line.split(' ')
            for t in tokens:
                try:
                    wID = words[t][0]
                except:
                    wID = words['<unk>'][0]
                corpus.append(wID)
                
    return [vocab,words,corpus]

class Embedder(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
    def forward(self, x):
        return self.embed(x.int())

class PositionalEncoder(nn.Module):
    def __init__(self, d_model, max_seq_len = 4096, dropout = 0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        # create constant 'pe' matrix with values dependant on 
        # pos and i
        pe = torch.zeros(max_seq_len, d_model)
        for pos in range(max_seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = \
                math.sin(pos / (10000 ** ((2 * i)/d_model)))
                pe[pos, i + 1] = \
                math.cos(pos / (10000 ** ((2 * (i + 1))/d_model)))
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # make embeddings relatively larger
        x = x * math.sqrt(self.d_model)
        #add constant to embedding
        seq_len = x.size(1)
        pe = Variable(self.pe[:,:seq_len], requires_grad=False)
        if x.is_cuda:
            pe = pe.cuda()
        x = x + pe
        return self.dropout(x)
    
class Norm(nn.Module):
    def __init__(self, d_model, eps = 1e-6):
        super().__init__()
    
        self.size = d_model
        
        # create two learnable parameters to calibrate normalisation
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        
        self.eps = eps
    
    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) \
        / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm

def attention(q, k, v, d_k, p, mask=None, dropout=None):
    
    scores = torch.matmul(q, k.transpose(-2, -1)) /  math.sqrt(d_k)
    
    if mask is not None:
        mask = mask.unsqueeze(1)
        scores = scores.masked_fill(mask == 0, -1e9)


    ## ---- Modified part for part 2 ----
    global BOOST_A_D_ATTENTION, BOOST_BIAS
    if BOOST_A_D_ATTENTION:
        sq_len = scores.size(-1)
        if sq_len > 18:
            scores[:, :, 18, 2] = scores[:, :, 18, 2] + BOOST_BIAS
            scores[:, :, 18, 8] = scores[:, :, 18, 8] + BOOST_BIAS
    
    ## Modified end
    scores = F.softmax(scores, dim=-1)
    
    if dropout is not None:
        scores = dropout(scores)
        
    output = torch.matmul(scores, v)
    return output

class MultiHeadAttention(nn.Module):
    def __init__(self, heads, d_model, seqlen, norm, opt, dropout = 0.1):
        super().__init__()
        
        self.d_model = d_model
        self.d_k = d_model // heads
        self.h = heads
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.sigma = torch.ones([seqlen,seqlen],dtype=torch.float32)
        self.sigma = self.sigma.to(opt.device)
        self.norm = norm
        self.opt = opt
        
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)
    
    def forward(self, q, k, v, mask=None):
        
        bs = q.size(0)
        
        # perform linear operation and split into N heads
        k = self.k_linear(k).view(bs, -1, self.h, self.d_k)
        q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k)
        
        # transpose to get dimensions bs * N * sl * d_model
        k = k.transpose(1,2)
        q = q.transpose(1,2)
        v = v.transpose(1,2)

        scores = attention(q, k, v, self.d_k, self.norm, mask, self.dropout)

        # concatenate heads and put through final linear layer
        concat = scores.transpose(1,2).contiguous().view(bs, -1, self.d_model)
        output = self.out(concat)
    
        return output

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout = 0.1):
        super().__init__() 
    
        # We set d_ff as a default to 2048
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x):
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x
    
def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class CosineWithRestarts(torch.optim.lr_scheduler._LRScheduler):

    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 T_max: int,
                 eta_min: float = 0.,
                 last_epoch: int = -1,
                 factor: float = 1.) -> None:
        # pylint: disable=invalid-name
        self.T_max = T_max
        self.eta_min = eta_min
        self.factor = factor
        self._last_restart: int = 0
        self._cycle_counter: int = 0
        self._cycle_factor: float = 1.
        self._updated_cycle_len: int = T_max
        self._initialized: bool = False
        super(CosineWithRestarts, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        """Get updated learning rate."""
        # HACK: We need to check if this is the first time get_lr() was called, since
        # we want to start with step = 0, but _LRScheduler calls get_lr with
        # last_epoch + 1 when initialized.
        if not self._initialized:
            self._initialized = True
            return self.base_lrs

        step = self.last_epoch + 1
        self._cycle_counter = step - self._last_restart

        lrs = [
            (
                self.eta_min + ((lr - self.eta_min) / 2) *
                (
                    np.cos(
                        np.pi *
                        ((self._cycle_counter) % self._updated_cycle_len) /
                        self._updated_cycle_len
                    ) + 1
                )
            ) for lr in self.base_lrs
        ]

        if self._cycle_counter % self._updated_cycle_len == 0:
            # Adjust the cycle length.
            self._cycle_factor *= self.factor
            self._cycle_counter = 0
            self._updated_cycle_len = int(self._cycle_factor * self.T_max)
            self._last_restart = step

        return lrs    
    
class DecoderLayerGPT(nn.Module):
    def __init__(self, d_model, heads, seqlen, norm, opt, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)
        
        self.attn_1 = MultiHeadAttention(heads, d_model, seqlen, norm, opt, dropout=dropout)
        self.ff = FeedForward(d_model, dropout=dropout)
        
    def forward(self, x, mask):
        x2 = self.norm_1(x)
        x = x + self.dropout_1(self.attn_1(x2, x2, x2, mask))
        x2 = self.norm_2(x)
        x = x + self.dropout_2(self.ff(x2))
        return x

class DecoderGPT(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, seqlen, norm, opt, dropout):
        super().__init__()
        self.N = N
        self.embed = Embedder(vocab_size, d_model)
        self.pe = PositionalEncoder(d_model, dropout=dropout)
        self.layers = get_clones(DecoderLayerGPT(d_model, heads, seqlen, norm, opt, dropout), N)
        self.norm = Norm(d_model)
    def forward(self, trg, mask):
        x = self.embed(trg)
        x = self.pe(x)
        for i in range(self.N):
            x = self.layers[i](x, mask)
        return self.norm(x)
    
class TransformerGPT(nn.Module):
    def __init__(self, vocab_size, d_model, N, heads, dropout,opt):
        super().__init__()
        self.decoder = DecoderGPT(vocab_size, d_model, N, heads, opt.seqlen, opt.norm, opt, dropout)
        self.decoder = self.decoder.to(opt.device)
        self.out = nn.Linear(d_model, vocab_size)
        self.out = self.out.to(opt.device)
        self.opt = opt
    def forward(self, trg, trg_mask):
        d_output = self.decoder(trg, trg_mask)
        if self.opt.tied == 0:
            output = self.out(d_output)
        else:
            output = torch.matmul(d_output,self.decoder.embed(self.opt.indices).transpose(0,1))
                    
        return [d_output,output]
    
class MyHead(nn.Module):
    def __init__(self,dims):
        super().__init__()
        self.head = nn.Linear(dims,1)
    def forward(self,cls):
        result = self.head(cls)
        return result
    
def get_modelGPT(opt, vocab_size):
    
    assert opt.d_model % opt.heads == 0
    assert opt.dropout < 1
    
    model = TransformerGPT(vocab_size, opt.d_model, opt.n_layers, opt.heads, opt.dropout, opt)
       
    if opt.loadname is not None:
        print("loading pretrained weights...")
        model.load_state_dict(torch.load(opt.loadname, map_location=opt.device))
    else:
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p) 
    
    model = model.to(opt.device)
    
    return model    

def example(model, opt):
    
    model.eval()
    
    good = [1067,701,1979,1005,2041,658,1740,606,1707,42]
    bad = [946,1322,2487,314,1445,127,1959,2344,1947,2105,1441,885]  
       
    aa = opt.seqlen
    bb = 1
    opt.bb = bb
    offsets = []
    stride = int(len(opt.test)/bb)
    while (stride % 20) > 0:
        stride = stride - 1
    for i in range(0,len(opt.test),stride):
        offsets.append(i)
        
    nopeak_mask = np.triu(np.ones((bb,aa,aa),dtype=np.int32),k=1)
    mask = torch.from_numpy(nopeak_mask) == 0
    mask = mask.to(opt.device)
    
    print('GOOD Examples:')
    avg = 0.0
    for i in good:
        trg = torch.zeros((bb,aa),dtype=torch.long)
        ans = torch.zeros((bb,opt.vocab_size),dtype=torch.float)
        for j in range(aa):
            trg[0,j] = opt.test[i*aa+j]
            if j == 19:
                ans[0,trg[0,j]] = 1.0
            text = decode_formula(opt,trg)
        trg = trg.to(opt.device)
        ans = ans.to(opt.device)

        [d_output,preds] = model(trg, mask)
        logits = torch.exp(preds[:,18,:])
        numer = logits * ans
        numer = torch.sum(numer,dim=1)
        denom = torch.sum(logits,dim=1)
        probs = numer / denom
        print('%s %7.3f%%' % (text,100.0*probs[0].item()))
        avg = avg + probs[0].item()
    print('                                                                       Average: %7.3f%%' % (100.0*avg/float(len(good))))
    print(' ')
    
    # Add code to capture (and display) data for your attention heat map 
    # for good examples here.
               
    print('BAD Examples:')
    avg = 0.0
    for i in bad:
        trg = torch.zeros((bb,aa),dtype=torch.long)
        ans = torch.zeros((bb,opt.vocab_size),dtype=torch.float)
        for j in range(aa):
            trg[0,j] = opt.test[i*aa+j]
            if j == 19:
                ans[0,trg[0,j]] = 1.0
            text = decode_formula(opt,trg)
        trg = trg.to(opt.device)
        ans = ans.to(opt.device)

        [d_output,preds] = model(trg, mask)
        logits = torch.exp(preds[:,18,:])
        numer = logits * ans
        numer = torch.sum(numer,dim=1)
        denom = torch.sum(logits,dim=1)
        probs = numer / denom
        top3_values, top3 = torch.topk(logits, k=3)
        print('%s %7.3f%% %5s %5s %5s' % (text,100.0*probs[0].item(),
                                         opt.vocab[top3[0,0]],
                                         opt.vocab[top3[0,1]],
                                         opt.vocab[top3[0,2]]))
        avg = avg + probs[0].item()
    print('                                                                       Average: %7.3f%%' % (100.0*avg/float(len(bad))))
    print(' ')           
    
    # Add code to capture (and display) data for your attention heat map 
    # for bad examples here.  Also, add code to adjust attention, scores,
    # the no_peak mask, etc. here.  Redisplay the heatmap for the revised
    # attention and show the impact on results.


def print_results(model, opt):
    
    model.eval()
    
   # Read the file
    with open('results.txt', 'r') as f:
        lines = f.readlines()

    # Filter lines that contain "ans = a * a" and keep line numbers
    filtered_lines = [(i+1, line) for i, line in enumerate(lines) if 'ans = a * d' in line]

    # Sort by the percentage value (last column)
    sorted_lines = sorted(filtered_lines, key=lambda x: float(x[1].strip().split()[-1].rstrip('%')))

    # Write to a new file with line numbers
    with open('results_a_times_a_sorted.txt', 'w') as f:
        for line_num, line in sorted_lines:
            f.write(f"{line_num:4d}: {line}")

    # 
    good = [line_num - 1 for line_num, line in sorted_lines[-10:]]
    bad = [line_num - 1 for line_num, line in sorted_lines[:10]]

    aa = 20
    bb = 1
    opt.bb = bb
    offsets = []
    stride = int(len(opt.test)/bb)
    while (stride % 20) > 0:
        stride = stride - 1
    for i in range(0,len(opt.test),stride):
        offsets.append(i)
        
    nopeak_mask = np.triu(np.ones((bb,aa,aa),dtype=np.int32),k=1)
    mask = torch.from_numpy(nopeak_mask) == 0
    mask = mask.to(opt.device)

    good_trgs = []
    print('GOOD Examples:')
    vocab = opt.vocab
    avg = 0.0
    for i in good:
        trg = torch.zeros((bb,aa),dtype=torch.long)
        ans = torch.zeros((bb,opt.vocab_size),dtype=torch.float)
        for j in range(aa):
            if opt.results[i*aa+j] != 0:   
                trg[0,j] = opt.results[i*aa+j]
            if j == 19:
                ans[0,trg[0,j]] = 1.0
        
        # Store trg after fully populating it
        good_trgs.append(trg.clone())
        text = decode_formula(opt,trg)
    
        trg = trg.to(opt.device)
        ans = ans.to(opt.device)

        [d_output,preds] = model(trg, mask)
        logits = torch.exp(preds[:,18,:])
        numer = logits * ans
        numer = torch.sum(numer,dim=1)
        denom = torch.sum(logits,dim=1)
        probs = numer / denom
        print('%s %7.3f%%' % (text,100.0*probs[0].item()))
        avg = avg + probs[0].item()
    print('                                                                       Average: %7.3f%%' % (100.0*avg/float(len(good))))
    print(' ')

        # Add code to capture (and display) data for your attention heat map 
        # for good examples here.


    # Add code to capture (and display) data for your attention heat map 
    # for good examples here.
               
    bad_trgs = []     
    print('BAD Examples:')
    avg = 0.0
    for i in bad:
        trg = torch.zeros((bb,aa),dtype=torch.long)
        ans = torch.zeros((bb,opt.vocab_size),dtype=torch.float)
        for j in range(aa):
            trg[0,j] = opt.test[i*aa+j]
            if j == 19:
                ans[0,trg[0,j]] = 1.0
        
        # Store trg after fully populating it
        bad_trgs.append(trg.clone())
        text = decode_formula(opt,trg)
        
        trg = trg.to(opt.device)
        ans = ans.to(opt.device)

        [d_output,preds] = model(trg, mask)
        logits = torch.exp(preds[:,18,:])
        numer = logits * ans
        numer = torch.sum(numer,dim=1)
        denom = torch.sum(logits,dim=1)
        probs = numer / denom
        top3_values, top3 = torch.topk(logits, k=3)
        print('%s %7.3f%% %5s %5s %5s' % (text,100.0*probs[0].item(),
                                            opt.vocab[top3[0,0]],
                                            opt.vocab[top3[0,1]],
                                            opt.vocab[top3[0,2]]))
        avg = avg + probs[0].item()
    trgs = (good_trgs, bad_trgs)
    print('                                                                       Average: %7.3f%%' % (100.0*avg/float(len(bad))))
    print(' ')
    plot_trg(opt, model, trgs, 'bad', 0)
    plot_trg(opt, model, trgs, 'good', 9)
    # Add code to capture (and display) data for your attention heat map 
    # for bad examples here.  Also, add code to adjust attention, scores,
    # the no_peak mask, etc. here.  Redisplay the heatmap for the revised
    # attention and show the impact on results.

    test_trg = bad_trgs[0]
    test_trg = test_trg.to(opt.device)
    test_manual_attention(opt, model, test_trg)


    ## ---- printing bad subsets for part 2 ----
    global BOOST_A_D_ATTENTION
    BOOST_A_D_ATTENTION = True

    print('Part 2, Improved bad examples:')
    avg_imp = 0.0
    for i, trg in enumerate(bad_trgs):
        aa = 20
        bb = 1
        ans = torch.zeros((bb, opt.vocab_size), dtype=torch.float)

        ans[0, trg[0, 19]] = 1.0

        text = decode_formula(opt, trg)
        trg = trg.to(opt.device)
        ans = ans.to(opt.device)

        [d_output, preds] = model(trg, mask)
        logits = torch.exp(preds[:, 18, :])
        numer = (logits * ans).sum(dim=1)
        denom = logits.sum(dim=1)
        probs = numer / denom

        # top 3
        top3_values, top3 = torch.topk(logits, k=3)
        print('%s %7.3f%% %5s %5s %5s' %(
            text,
            100.0 * probs[0].item(),
            opt.vocab[top3[0, 0]],
            opt.vocab[top3[0, 1]],
            opt.vocab[top3[0, 2]]
        ))

        avg_imp += probs[0].item()

    print('                                                                       Average: %7.3f%%' % (100.0*avg_imp/float(len(bad_trgs))))
    print(' ')

    BOOST_A_D_ATTENTION = False


def plot_trg(opt, model, trgs, name, i):

    if name == 'good':
        trg = trgs[0][i]
    else:
        trg = trgs[1][i]
    wq = model.decoder.layers[0].attn_1.q_linear.weight.data
    wk = model.decoder.layers[0].attn_1.k_linear.weight.data
    vocab = opt.vocab
    emb = model.decoder.embed(trg)
    seq_len = emb.shape[1]
    Q = emb @ wq.T
    K = emb @ wk.T
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (Q.shape[-1] ** 0.5)


    labels = [vocab[trg[0, j].item()] for j in range(seq_len)]
    max_ticks = 20
    step = max(1, seq_len // max_ticks)
    positions = np.arange(0, seq_len, step)
    labels_sub = [labels[i] if len(labels[i]) <= 10 else labels[i][:10] + '…' for i in positions]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(scores[0].cpu().detach().numpy(), cmap='viridis', aspect='auto')
    fig.colorbar(im, ax=ax)
    ax.set_title(f'Attention weights ({name} example {i}, prediceted = {vocab[trg[0,19].item()]})')

    # Move x-axis to the top
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xticks(positions)
    ax.set_xticklabels(labels_sub, rotation=90, fontsize=8)
    ax.set_xlabel('Query token')

    # Left y-axis (keys)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels_sub, fontsize=8)
    ax.set_ylabel('Key token')

    fig.tight_layout()
    plt.show()
    
def decode_formula(opt,trg):
    vocab = opt.vocab
    text = '[START] a %5s b %5s c %5s d %5s ' % (vocab[trg[0,2]],
                                                 vocab[trg[0,4]],
                                                 vocab[trg[0,6]],
                                                 vocab[trg[0,8]])
    text = text + '[VARS] %s %s [EQ] ans = %s %s %s [ANS] %5s' % (vocab[trg[0,10]],
                                                                  vocab[trg[0,11]],
                                                                  vocab[trg[0,15]],
                                                                  vocab[trg[0,16]],
                                                                  vocab[trg[0,17]],
                                                                  vocab[trg[0,19]])    
    return(text)



#### ---- Manual ----####

def manual_attention(q_list, k_list, v_list):


    seq_len = len(q_list)
    d_k = len(q_list[0])
    out_list = []

    for i in range(seq_len):
        # scores[i][j] = (q_i * k_j) / sqrt(d_k)
        scores = []
        for j in range(seq_len):
            dot = 0.0
            for t in range(d_k):
                dot += q_list[i][t] * k_list[j][t]

            scores.append(dot / math.sqrt(d_k))


        # softmax over scores
        max_s = max(scores)
        exp_scores = []
        for s in scores:
            exp_scores.append(math.exp(s - max_s))
        denom = 0.0
        for e in exp_scores:
            denom += e
        weights = []
        for e in exp_scores:
            weights.append(e / denom )

        
        # weighted sum
        out_vec = [0.0 for _ in range(d_k)]

        for j in range(seq_len):
            w = weights[j]
            for t in range(d_k):
                out_vec[t] += w * v_list[j][t]

        out_list.append(out_vec)


    return out_list



def test_manual_attention(opt, model, trg):
  
    model.eval()
    with torch.no_grad():
        # embeddings
        emb = model.decoder.embed(trg)           
        d_model = emb.size(-1)
        heads = opt.heads
        d_k = d_model // heads
        seq_len = emb.size(1)

        # get linear weights
        attn_layer = model.decoder.layers[0].attn_1
        wq = attn_layer.q_linear.weight.data     
        wk = attn_layer.k_linear.weight.data
        wv = attn_layer.v_linear.weight.data

        # Q, K, V using PyTorch
        Q_full = torch.matmul(emb, wq.t())       
        K_full = torch.matmul(emb, wk.t())       
        V_full = torch.matmul(emb, wv.t())       


        Q_head = Q_full[0, :, 0:d_k]             
        K_head = K_full[0, :, 0:d_k]
        V_head = V_full[0, :, 0:d_k]


        # Transformer attention output for head 0 (PyTorch)
        scores = torch.matmul(Q_head, K_head.t()) / math.sqrt(d_k)  
        weights = torch.softmax(scores, dim=-1)                      
        out_pt = torch.matmul(weights, V_head)                       

        # Convert to Python lists and run manual_attention
        q_list = Q_head.tolist()
        k_list = K_head.tolist()
        v_list = V_head.tolist()
        out_manual = manual_attention(q_list, k_list, v_list)        

        # Compare for the answer token position (index 18)
        idx = 18 
        print("=== Transformer attention output (head 0, token 18) ===")
        print(out_pt[idx].tolist())  

        print("\n=== Manual attention output (head 0, token 18) ===")
        print(out_manual[idx])       





    
def main():
    
    random.seed(42)
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-no_cuda', action='store_true')
    parser.add_argument('-SGDR', action='store_true')
    parser.add_argument('-epochs', type=int, default=20)
    parser.add_argument('-d_model', type=int, default=512)
    parser.add_argument('-n_layers', type=int, default=6)
    parser.add_argument('-heads', type=int, default=8)
    parser.add_argument('-dropout', type=int, default=0.1)
    parser.add_argument('-batchsize', type=int, default=1)
    parser.add_argument('-printevery', type=int, default=100)
    parser.add_argument('-lr', type=float, default=0.00001)
    parser.add_argument('-seqlen', type=int, default=512)
    parser.add_argument('-threshold', type=int, default=0)
    parser.add_argument('-savename', type=str)    
    parser.add_argument('-loadname', type=str)    
    parser.add_argument('-tied', type=int, default=1)
    parser.add_argument('-dir_name', type=str,default='model')
    parser.add_argument('-norm', type=float, default=0.0)
                
    opt = parser.parse_args()
    opt.verbose = False    
    
    opt.device = 0 if opt.no_cuda is False else -1
    if opt.device == 0:
        if torch.cuda.is_available():
            opt.device = torch.device("cuda:0")
        else:
            print("CUDA not available, using CPU instead")
            opt.device = torch.device("cpu")
    else:
        opt.device = torch.device("cpu")
        
    [opt.vocab,opt.words,opt.train] = read_encode('train.txt',[],{},[],0)
    print('vocab: %d train: %d' % (len(opt.vocab),len(opt.train)))
    [opt.vocab,opt.words,opt.test] = read_encode('test.txt',opt.vocab,opt.words,[],-1)
    print('vocab: %d test: %d' % (len(opt.vocab),len(opt.test)))
    [opt.vocab,opt.words,opt.valid] = read_encode('valid.txt',opt.vocab,opt.words,[],-1)
    print('vocab: %d valid: %d' % (len(opt.vocab),len(opt.test)))
    #####ADDED CODE HERE#######

    [a,b,opt.results] = read_encode('results.txt',opt.vocab,opt.words,[],-1)
    filtered_values = [x for x in opt.results if x != 0]
    opt.results = filtered_values
    print('vocab: %d results: %d' % (len(opt.vocab),len(opt.results)))
    ###########################
        
    obs = len(opt.train)
    opt.vocab_size = len(opt.vocab)
    temp = []
    for i in range(opt.vocab_size):
        temp.append(i)
    opt.indices = torch.tensor(temp)
    opt.indices = opt.indices.to(opt.device)
    
    model = get_modelGPT(opt,opt.vocab_size)
        
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])        
    text = 'total params: %d' % (params)
    print(text)
            
    example(model,opt)
    print_results(model,opt)
        
if __name__ == "__main__":
    main()     
