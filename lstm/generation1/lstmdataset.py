import numpy as np
import torch
import pickle
from sklearn.model_selection import train_test_split
import pandas as pd
from nltk.tokenize import word_tokenize,sent_tokenize
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import TensorDataset
import nltk
def tokenize(text):
    return word_tokenize(str(text).lower())

def to_onehot(labels, num_classes):
        y = torch.zeros(len(labels), num_classes)
        y.scatter_(1, labels.unsqueeze(1), 1)
        return y

def pad_sequences(sequences, maxlen):
    padded = torch.zeros(len(sequences), maxlen, dtype=torch.long)
    for i, seq in enumerate(sequences):
        if len(seq) > maxlen:
            padded[i] = torch.tensor(seq[:maxlen], dtype=torch.long)  # truncate from end
        else:
            padded[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)  # pad on right
    return padded

def texts_to_sequences(texts, word_index, add_special_tokens=True):
    sequences = []
    for text in texts:
        tokens = tokenize(text)
        if add_special_tokens:
            tokens = ['<START>'] + tokens + ['<END>']
        seq = [word_index.get(word, word_index["<OOV>"]) for word in tokens]
        sequences.append(seq)
    return sequences



def create_labels(sequences):
    X = sequences[:, :-1]
    y = sequences[:, 1:]
    return X, y



def dataset(data,seed,vocab_size = 15000, max_seq_len = 128):
    filename=rf"/home/michael/python/lstm//generation1/vocab_lstm{seed}.pkl"
    most_common=vocab_size

    all_sentences = []
    for text in data['text']:
        sents = sent_tokenize(str(text))
        # Keep sentences that can be used for training (need at least 10 tokens)
        sents = [s for s in sents if len(word_tokenize(s)) >= 10]
        all_sentences.extend(sents)

    # Split data
    X_temp, X_test = train_test_split(all_sentences, test_size=0.1, random_state=seed)
    X_train, X_val = train_test_split(X_temp, test_size=0.2, random_state=seed)
    
    # Build vocabulary from training data only
    word_counts = {}
    for text in X_train:
        for word in tokenize(text):
            word_counts[word] = word_counts.get(word, 0) + 1

    # Keep more words
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
    sorted_words = sorted_words[:most_common]
    
    PAD_TOKEN = "<PAD>"
    OOV_TOKEN = "<OOV>"
    START_TOKEN = "<START>"  # Add start token for generation
    END_TOKEN = "<END>"      # Add end token
    
    word_index = {
        PAD_TOKEN: 0,
        OOV_TOKEN: 1,
        START_TOKEN: 2,
        END_TOKEN: 3
    }
    for i, (word, count) in enumerate(sorted_words):
        word_index[word] = i + 4  # Starting from 4

    idx_to_word = {idx: word for word, idx in word_index.items()}
    total_words = len(word_index)
    
    # Save vocabulary
    vocab_dict_lstm = {
        "word_index": word_index,
        "idx_to_word": idx_to_word,
        "total_words": total_words
    }
    with open(filename, 'wb') as f:
        pickle.dump(vocab_dict_lstm, f)

    # Convert to sequences
    train_sequences = texts_to_sequences(X_train, word_index)
    val_sequences = texts_to_sequences(X_val, word_index)
    test_sequences = texts_to_sequences(X_test, word_index)
    
    # Pad sequences
    train_padded = pad_sequences(train_sequences, maxlen=max_seq_len)
    val_padded = pad_sequences(val_sequences, maxlen=max_seq_len)
    test_padded = pad_sequences(test_sequences, maxlen=max_seq_len)
    
    # Create input-output pairs (X: input sequence, y: target sequence shifted by 1)
    X_train_final, y_train_final = create_labels(train_padded)
    X_val_final, y_val_final = create_labels(val_padded)
    X_test_final, y_test_final = create_labels(test_padded)
    
    return (
        X_train_final, X_val_final, X_test_final,
        y_train_final, y_val_final, y_test_final,
        total_words
    )


    __all__ = ['dataset', 'tokenize']