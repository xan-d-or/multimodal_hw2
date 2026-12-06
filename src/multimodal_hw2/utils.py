from typing import Literal
import torch.nn as nn
import torch
from torch import Tensor

class MyLayerNorm(nn.LayerNorm):
    def forward(self, input: Tensor) -> Tensor:
        input = input.transpose(1, 2)
        input = super().forward(input)
        return input.transpose(1, 2)

class AudioConvAdapter(nn.Module):
    """
    На входе - признаки одного или нескольких слоёв энкодера. На выходе - более короткая
    последовательность векторов той же размерности, что и эмбеддинги токенов Qwen.
    """

    def __init__(
        self,
        pooling_type: Literal['max', 'mean'] = 'max',
        input_dim: int = 768,
        kernel_size: int = 3,
        adapter_hidden_size: int = 512,
        qwen_hidden_size: int = 1024,
    ):
        super().__init__()
        if pooling_type == 'max':
            pooling1 = nn.MaxPool1d(3)
            pooling2 = nn.MaxPool1d(3)
            pooling3 = nn.MaxPool1d(3)
        elif pooling_type == 'mean':
            pooling1 = nn.AvgPool1d(3) 
            pooling2 = nn.AvgPool1d(3) 
            pooling3 = nn.AvgPool1d(3) 
        else:
            raise ValueError('Неизвестный пулинг')
        
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, adapter_hidden_size, kernel_size),
            nn.GELU(),
            pooling1,
            MyLayerNorm(adapter_hidden_size),

            nn.Conv1d(adapter_hidden_size, adapter_hidden_size, kernel_size),
            nn.GELU(),
            pooling2,
            MyLayerNorm(adapter_hidden_size),

            nn.Conv1d(adapter_hidden_size, qwen_hidden_size, kernel_size),
            nn.GELU(),
            pooling3,
            MyLayerNorm(qwen_hidden_size),
        )

    def forward(self, x: torch.Tensor):
        x = x.transpose(1, 2)
        x = self.net(x)
        return x.transpose(1, 2)