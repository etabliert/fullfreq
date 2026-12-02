import stanza
import spacy
import orjson
from tqdm import tqdm
import csv
from collections import Counter
import re
import time
import torch
import multiprocessing as mp
torch.backends.cudnn.benchmark = True

# --- CONFIG ---
lang = "de"
pos_batch_size = 32768
doc_batch = 512
tokenizing_workers = 6
tagging_workers = 4
# --- config end ---

nlp = None
tag_batch = []
read_batch = []
total_tokens = 0
total_docs = 0
old_time = time.time()
old_docs = 0
old_tokens = 0

def report():
    global total_tokens, total_docs
    elapsed = time.time() - start_time
    tqdm.write(f"Processed docs: {total_docs}, tokens: {total_tokens} | {round(total_docs/elapsed, 1)} docs/s, {round(total_tokens/elapsed, 1)} tokens/s")

def get_nlp():
    global nlp

    if nlp is None:
        nlp = stanza.Pipeline(lang, package="default_fast", processors="tokenize,pos", tokenize_pretokenized=True, use_gpu=True, pos_batch_size=pos_batch_size, verbose=False)
    return nlp

def reading(dataset, length):
    global read_batch
    rbatch = []
    for line in tqdm(open(dataset, encoding="utf-8"), total=length, desc="Reading progress", position=0):
        e = orjson.loads(line)
        text = re.sub(r"\S{50,}", " ", e["text"])
        rbatch.append(e)

        if len(rbatch) >= 512:
            read_batch.append(rbatch)
            rbatch = []
    if rbatch: read_batch.append(rbatch)

def tokenizing(local_batch):
    nlp_token = spacy.blank(lang)
    global tag_batch
    tag_batch = []
    pieces = []
    pack = []
    for line in local_batch:
        text = re.sub(r"\S{50,}", " ", line["text"])
        sentences = re.split(r'(?<=[.!?])\s+', text)    # wont work for some languages, needs fix maybe

        for sentence in sentences:      # kinda disregards sentences and puts every token into a pack of 100 tokens. improves speed by a lot
            if not sentence.strip():
                continue
            tokenized = nlp_token(sentence)
            tSentence = [token.text for token in tokenized]
            for token in tSentence:
                pieces.append(token)
                if len(pieces) >= 100:
                    pack.append(pieces)
                    pieces = []
    if pieces: pack.append(pieces)
    tag_batch.append(pack)

    return tag_batch

def tagging(current_batch):
    freq = Counter()
    nlp = get_nlp()
    batch_docs = 0
    batch_tokens = 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        docs_doc = [stanza.Document([], text=pack) for pack in current_batch]
        docs = nlp(docs_doc)
    for doc in docs:
        batch_docs += 1
        for sentence in doc.sentences:
            for w in sentence.words: 
                batch_tokens += 1
                word = w.text
                pos = w.upos
                freq[(word.lower(), pos)] += 1
    return freq, batch_docs, batch_tokens

def main():
    global progressBar
    dataset = f"fineweb_data_{lang}.jsonl"

    length = sum(1 for l in open(dataset, encoding="utf-8"))
    progressBar = tqdm(total=length, desc="Tagging progress", position=1)
    tokenized_doc = []
    tagged_doc = []
    global total_tokens, total_docs
    print(f"Started processing {lang}: {dataset}, {length} documents")

    reading(dataset, length)

    with mp.Pool(tokenizing_workers) as pool:
        for read in tqdm(pool.imap_unordered(tokenizing, read_batch), total=len(read_batch), desc="Tokenizing progress"):
            tokenized_doc.append(read)

    global start_time
    start_time = time.time()
    with mp.Pool(tagging_workers) as pool:
        for tokenized, batch_docs, batch_tokens in pool.imap_unordered(tagging, tokenized_doc):
            actual_docs = min(doc_batch, length - total_docs)
            total_docs += actual_docs
            total_tokens += batch_tokens
            tagged_doc.append(tokenized)
            progressBar.update(actual_docs)
            report()
        progressBar.close()

    tagged_docs = Counter()
    for count in tagged_doc:
        tagged_docs.update(count)

    with open(f"word_frequency_{lang}.csv", "w", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "upos", "count"])
        for (word, pos), count in tagged_docs.most_common():
            if pos != "PUNCT" and pos != "SYM" and pos != "X":
                writer.writerow([word, pos, count])

if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()