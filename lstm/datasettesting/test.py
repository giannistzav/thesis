import csv
from entropyfunc import tokenize, self_bleu, entropy, distinct_n

datasetfile = 'dataset2.csv'
sentences = []

sentences_raw = []
with open(f"/home/michael/python/lstm/generation2/{datasetfile}", "r", encoding="utf-8") as f:
    for row in csv.reader(f):
        if row and row[0].strip():
            sentences_raw.append(row[0].strip())
sentences_raw = sentences_raw[:20000]

# -------- METRICS --------

self_bleu_score = self_bleu(sentences_raw)
H1 = entropy(sentences_raw, 1)
H2 = entropy(sentences_raw, 2)
H3 = entropy(sentences_raw, 3)
distinct_1 = distinct_n(sentences_raw, 1)
distinct_2 = distinct_n(sentences_raw, 2)
distinct_3 = distinct_n(sentences_raw, 3)



# -------- OUTPUT --------
print("Dataset:", datasetfile)
print("Number of sentences:", len(sentences_raw))
print()
print("Self-BLEU:", self_bleu_score)
print("Unigram entropy (H1):", H1)
print("Bigram entropy  (H2):", H2)
print("Trigram entropy (H3):", H3)
print(f"Distinct-1: {distinct_1:.4f}")
print(f"Distinct-2: {distinct_2:.4f}")
print(f"Distinct-3: {distinct_3:.4f}")