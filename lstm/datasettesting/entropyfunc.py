import re
import math
from collections import Counter
import math
import string
from collections import Counter
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction




def removepunctuation(s):
    s = s.lower()
    # Replace punctuation with space
    translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
    s = s.translate(translator)
    # Normalize whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def tokenize(sentence):
    sentence = removepunctuation(sentence)
    return sentence.split()

def unique(pieces):#returns dictionary
  return set(list(pieces))



def cutintopieces(string,n):#returns string
  string=string.lower()
  pieces=[]
  for i in range(0,len(string),n-1):
    if i+n>len(string):
      break
    a=string[i:i+n]
    pieces.append(a)
  return pieces



def entropy(sentences, n):
    ngrams = []

    for sent in sentences:
        tokens = tokenize(sent)
        for i in range(len(tokens) - n + 1):
            ngrams.append(tuple(tokens[i:i+n]))

    if not ngrams:
        return 0

    counts = Counter(ngrams)
    total = sum(counts.values())

    H = 0.0
    for c in counts.values():
        p = c / total
        H -= p * math.log2(p)

    return H



def ttr(string):#type-token-ratio
    a=len(unique(string))
    b=len(string)
    return a/b

def self_bleu(sentences, max_samples=500):
    smoothie = SmoothingFunction().method1
    scores = []
    
    # Tokenize all sentences once
    tokenized_sents = [tokenize(sent) for sent in sentences[:max_samples]]
    
    for i, hypothesis in enumerate(tokenized_sents):
        references = tokenized_sents[:i] + tokenized_sents[i+1:]
        if not references:
            continue
        score = sentence_bleu(
            references,
            hypothesis,
            smoothing_function=smoothie,
            weights=(0.25, 0.25, 0.25, 0.25)  # optional: explicit 4-gram BLEU
        )
        scores.append(score)

    return sum(scores) / len(scores) if scores else 0.0

def distinct_n(sentences, n):
    tokens = [tok for sent in sentences for tok in tokenize(sent)]
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    return len(set(ngrams)) / len(ngrams) if ngrams else 0