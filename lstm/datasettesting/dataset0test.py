import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import math
import time
import random
from entropyfunc import tokenize, self_bleu, entropy, distinct_n

text_num = 20000
data = pd.read_csv(r"/home/michael/python/lstm/AI_Human.csv")
human = data.loc[data['generated'] == 0.0].reset_index(drop=True).head(text_num)


self_bleu_score = self_bleu(human['text'])
H1 = entropy(human['text'], 1)
H2 = entropy(human['text'], 2)
H3 = entropy(human['text'], 3)

print(self_bleu_score)
print(H1)
print(H2)
print(H3)
