import torch
import torch.nn.functional as F
import pickle
import random
from lstmmodel import LSTMModel
import csv
from safetensors import safe_open
from tqdm import tqdm


vocab_file = 'vocab_lstm828.pkl'
lstm_file = 'lstm180k-828_best.safetensors'
datasetfile = 'dataset2part2.csv'
no_of_generated_texts = 90000
# Load the vocabulary
with open(rf"/home/michael/python/lstm/generation2/{vocab_file}", "rb") as f:
    vocab = pickle.load(f)

word_index = vocab['word_index']
idx_to_word = vocab['idx_to_word']
total_words = vocab['total_words']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def clean_generated_text(text):
    tokens = text.replace("<START>", "").replace("<END>", "").split()
    tokens = [t for t in tokens if t not in ["<OOV>", "<PAD>", ""]]
    return " ".join(tokens)

def generate_text(
    model,
    start_token,
    idx_to_word,
    max_new_tokens=200,
    temperature=0.9,
    top_k=40,
    top_p=0.9,
    repetition_penalty=1.1,
    device="cuda"):

    model.eval()

    generated = start_token.clone().to(device)
    batch_size = generated.size(0)

    with torch.no_grad():
        for _ in range(max_new_tokens):

            outputs = model(generated)  
            next_token_logits = outputs[:, -1, :]  # (batch, vocab)

            # ---- REPETITION PENALTY ----
            for i in range(batch_size):
                for token in set(generated[i].tolist()):
                    next_token_logits[i, token] /= repetition_penalty

            # ---- TEMPERATURE ----
            next_token_logits = next_token_logits / temperature

            # ---- TOP-K FILTERING ----
            if top_k > 0:
                top_k_vals, top_k_idx = torch.topk(next_token_logits, top_k)
                mask = torch.full_like(next_token_logits, float("-inf"))
                mask.scatter_(1, top_k_idx, top_k_vals)
                next_token_logits = mask

            # ---- TOP-P (NUCLEUS) FILTERING ----
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(next_token_logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(probs, dim=-1)

                cutoff = cum_probs > top_p
                cutoff[:, 1:] = cutoff[:, :-1].clone()
                cutoff[:, 0] = False

                sorted_logits[cutoff] = float("-inf")
                next_token_logits = torch.zeros_like(next_token_logits).scatter(
                    1, sorted_idx, sorted_logits
                )

            # ---- SAMPLE TOKEN ----
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            if next_token.item() == word_index["<END>"]:
                break
            generated = torch.cat([generated, next_token], dim=1)
    # ---- DECODE TO TEXT ----
    texts = []
    for seq in generated:
        words = [idx_to_word[idx.item()] for idx in seq if idx.item() in idx_to_word]
        final = clean_generated_text(" ".join(words))
        texts.append(final)

    return texts


##choose LSTM to generate text.
emb = 512
hidden_dim = 1024
num_layers = 2

model = LSTMModel(total_words= total_words,hidden_dim=hidden_dim ,num_layers=num_layers, embedding_dim=emb)




weights_path = rf"/home/michael/python/lstm/generation2/{lstm_file}"

state_dict = {}

with safe_open(weights_path, framework="pt", device="cpu") as f:
    for key in f.keys():
        state_dict[key] = f.get_tensor(key)

# Load into your model
model.load_state_dict(state_dict)
model.to(device)
model.eval()

texts = []

for i in tqdm(range(no_of_generated_texts)):
    start_token = torch.tensor([[word_index["<START>"]]], dtype=torch.long).to(device)

    start_word = start_token
    text = generate_text(model,idx_to_word = idx_to_word, start_token = start_word)
    texts.append(text[0])

with open(fr"/home/michael/python/lstm/generation2/{datasetfile}", "w", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["text"])
    for w in texts:
        writer.writerow([w])
