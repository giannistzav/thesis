import torch
import torch.nn.functional as F
import pandas as pd
from lstmmodel import LSTMModel
from safetensors.torch import load_file

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = LSTMModel(total_words, embedding_dim=128).to(device)
state_dict = load_file("lstm150k-final.safetensors")
model.load_state_dict(state_dict)
model.eval()

# Example vocab: token -> word
# Replace this with your actual vocab dictionary
vocab = {i: f"word{i}" for i in range(total_words)}

# ----------------- Generation function -----------------
def generate_text(model, start_tokens, max_len=50, temperature=1.0, device='cuda'):
    generated = start_tokens.clone().to(device)
    batch_size = start_tokens.size(0)
    hidden = None  # initialize LSTM hidden state

    for _ in range(max_len):
        outputs, hidden = model.lstm(generated[:, -1:], hidden)
        logits = model.fc(outputs[:, -1, :]) / temperature
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated = torch.cat((generated, next_token), dim=1)

    return generated

# ----------------- Decode tokens to words -----------------
def decode_tokens(batch_tokens, vocab):
    texts = []
    for tokens in batch_tokens:
        text = ' '.join([vocab[token.item()] for token in tokens])
        texts.append(text)
    return texts

# ----------------- Generate multiple sequences -----------------
num_sequences = 1000  # total texts you want
prompt_length = 5     # starting token length
gen_length = 50       # tokens to generate after prompt
batch_size = 32       # number of sequences to generate at once

all_texts = []

for i in range(0, num_sequences, batch_size):
    curr_batch_size = min(batch_size, num_sequences - i)
    # Random prompts (replace with actual prompts if you have)
    start_tokens = torch.randint(1, total_words, (curr_batch_size, prompt_length))
    generated_tokens = generate_text(model, start_tokens, max_len=gen_length, device=device)
    texts = decode_tokens(generated_tokens, vocab)
    all_texts.extend(texts)

# ----------------- Save to CSV -----------------
df = pd.DataFrame({"generated_text": all_texts})
df.to_csv("generated_texts.csv", index=False)
print("Saved generated texts to generated_texts.csv")
