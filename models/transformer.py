import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd)
        # regularization
        self.attn_dropout = nn.Dropout(0.1)
        self.resid_dropout = nn.Dropout(0.1)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k ,v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # non-causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        y = self.c_proj(y)
        return y

class Block(nn.Module):
    """ an unassuming Transformer block """

    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(n_embd, 4 * n_embd),
            c_proj  = nn.Linear(4 * n_embd, n_embd),
            act     = nn.ReLU(),
            dropout = nn.Dropout(0.1),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x)))) # MLP forward
        #self.mlpf = lambda x: m.c_proj(m.act(m.c_fc(x))) # MLP forward

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlpf(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, vocab_size=1, n_embd=32, n_head=4, n_block=3, n_classes=10):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_block = n_block
        self.n_classes = n_classes

        # Feature extraction
        conv1 = nn.Conv2d(in_channels=vocab_size, out_channels=vocab_size*n_embd//2, kernel_size=3, stride=1, padding=0, groups=vocab_size)
        conv2 = nn.Conv2d(in_channels=vocab_size*n_embd//2, out_channels=vocab_size*n_embd, kernel_size=3, stride=1, padding=0, groups=vocab_size)
        self.feature_extraction = nn.Sequential(conv1, nn.ReLU(), conv2, nn.ReLU())

        # Transformer
        self.wte = nn.Embedding(vocab_size+1, n_embd)  # Add a dummy token for the output class
        self.blocks = nn.ModuleList(Block(n_embd, n_head) for _ in range(n_block))
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, n_classes, bias=False)

    def forward(self, x):
        x = self.feature_extraction(x)
        b, c, h, w = x.size()
        nb_emb = x.permute(0, 2, 3, 1).reshape(b*h*w, self.vocab_size, self.n_embd)     # Embedding of the pixel neighborhood
        idx = torch.arange(0, self.vocab_size+1, dtype=torch.long).unsqueeze(0).to(x.device)
        tok_emb = self.wte(idx)  # Embedding of each spectral line (1, vocab_size+1, n_embd)
        x = torch.tile(tok_emb, (b*h*w, 1, 1))
        x[:, 0:-1] += nb_emb    # Final embedding encodes pixel spectral line index and pixel neighborhood
        for block in self.blocks:
            x = block(x)
        x = x[:, -1]    # Get the dummy token's final embedding (b*h*w, n_embd)
        x = self.ln_f(x)
        x = self.lm_head(x) # Get logits (batch*height*width, n_classes)

        return x.reshape(b, h, w, self.n_classes).permute(0, 3, 1, 2)

    def num_parameters(self):
        return sum([p.data.nelement() if p.requires_grad else 0 for p in self.parameters()])

    def init_weights(self):
        def init_module_deterministic(layer):
            if isinstance(layer, nn.Conv3d):
                nn.init.constant_(layer.weight, 1.0)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

            if isinstance(layer, nn.Conv2d):
                nn.init.constant_(layer.weight, 1.0)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

        def init_module(layer):
            if isinstance(layer, nn.Conv3d):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0.0)

        self.apply(fn=init_module)

