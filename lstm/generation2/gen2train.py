import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import pandas as pd
import nltk
from safetensors.torch import save_file
import math
import time
import wandb
from lstmdataset import dataset
import random 
from lstmmodel import LSTMModel


nltk.download('punkt')
# Time function to help with progress
def time_since(since):
    s = time.time() - since
    m = math.floor(s / 60)
    s -= m * 60
    return f'{m}m {s}s'

###

batch_size = 32
epochs = 120
text_num=180000
emb= 512
hidden = 1024
layers= 2
learning_rate = 3e-4
seq_len = 160
vocab_size =15000



projectname="tsoglaniagen2"

device = "cuda" if torch.cuda.is_available() else "cpu"

seed = random.randint(100,999) ###different seed for gen2
name = f"lstm{int(text_num/1000)}k-{seed}"


# Load Data
data = pd.read_csv(r"/home/michael/python/lstm/generation1/dataset1.csv").head(text_num)

X_train, X_val, X_test, y_train, y_val, y_test, total_words = dataset(data,seed,vocab_size= vocab_size ,max_seq_len= seq_len)

X_train = torch.LongTensor(X_train)
y_train = y_train.long()
X_val = torch.LongTensor(X_val)
y_val = y_val.long()
X_test = torch.LongTensor(X_test)
y_test = y_test.long()


train_data = TensorDataset(X_train, y_train)
val_data = TensorDataset(X_val, y_val)
test_data = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size)
test_loader = DataLoader(test_data, batch_size=batch_size)


#model
model = LSTMModel(total_words,embedding_dim=emb, hidden_dim= hidden, num_layers= layers).to(device)

#  loss , optimizer
criterion = nn.CrossEntropyLoss(ignore_index=0,label_smoothing= 0.05) ## ignore to padding=0
optimizer = optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=1e-5
)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.3, patience=2, verbose=True
)
#WandB
wandb.login()
wandb.init(
    project=projectname,
    name=name, 
    config={
        "epochs": epochs,
        "device": device,
        "batch_size": batch_size
    }
)

# Training
start = time.time()
best_val_loss = float("inf")
early_stop_counter = 0
early_stop_patience = 8

if device == "cuda":
    print("Start of training:")
    for epoch in range(epochs):
        model.train()
        train_loss=0.0
        train_correct = 0
        train_total = 0

        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch= y_batch.to(device).long()

            outputs = model(X_batch)  # (batch, seq_len, vocab_size)
            outputs = outputs.reshape(-1, outputs.size(-1))  # flatten
            y_batch = y_batch.reshape(-1)

            optimizer.zero_grad()
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0) # sum loss over samples
            
            preds = outputs.argmax(dim=1)
            mask = y_batch != 0
            train_correct += ((preds == y_batch) & mask).sum().item()
            train_total += mask.sum().item()

        # Eval
        model.eval()
        val_loss=0.0
        val_total=0
        val_correct=0
        with torch.no_grad():
            for X_val_batch, y_val_batch in val_loader:
                X_val_batch= X_val_batch.to(device)
                y_val_batch = y_val_batch.to(device).long()

                val_outputs = model(X_val_batch)
                val_outputs = val_outputs.reshape(-1, val_outputs.size(-1)) 
                y_val_batch = y_val_batch.reshape(-1)


                v_loss = criterion(val_outputs, y_val_batch)

                val_loss += v_loss.item() * X_val_batch.size(0)
                val_preds = val_outputs.argmax(dim=1)
                mask = y_val_batch != 0
                val_correct += ((val_preds == y_val_batch) & mask).sum().item()
                val_total += mask.sum().item()
        # Calculations
        train_loss /= train_total
        train_acc = train_correct / train_total
        val_loss /= val_total
        val_acc = val_correct / val_total

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0

            save_file(model.state_dict(), fr"/home/michael/python/lstm/generation2/{name}_best.safetensors")
            print("Best model saved")
        else:
            early_stop_counter += 1
            print(f"⚠️ No improvement in val loss for {early_stop_counter} epoch(s)")

        if early_stop_counter >= early_stop_patience:
            print("🛑 Early stopping triggered! Stopping training.")
            break



        scheduler.step(val_loss)
        
        print(f"Time: {time_since(start)}, "
            f"Epoch {epoch}, "
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_acc:.4f}, "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.4f}")
        
        wandb.log({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

    # Save model
    #save_file(model.state_dict(), f"{name}.safetensors")
else:
    print("de trexei se gpu")