import pickle
import tensorflow as tf
from src.captioning.utils import load_captions, create_tokenizer, load_tokenizer_from_file
from src.config import CAPTIONS_PATH

def check_data_quality():
    print("Loading captions...")
    caption_mapping, text_data = load_captions(CAPTIONS_PATH)
    
    print("Loading tokenizer...")
    try:
        tokenizer = load_tokenizer_from_file('tokenizer.pkl')
    except:
        print("Tokenizer not found, creating new one...")
        tokenizer = create_tokenizer(text_data)
        
    print(f"Vocabulary Size: {len(tokenizer.word_index)}")
    print(f"Num Words (top_k): {tokenizer.num_words}")
    
    print("Tokenizing...")
    sequences = tokenizer.texts_to_sequences(text_data)
    
    total_tokens = 0
    unk_tokens = 0
    unk_index = tokenizer.word_index.get('<unk>')
    
    if unk_index is None:
        print("Error: <unk> token not found in tokenizer!")
        return

    print(f"<unk> index: {unk_index}")

    for seq in sequences:
        total_tokens += len(seq)
        unk_tokens += seq.count(unk_index)
        
    print(f"Total Tokens: {total_tokens}")
    print(f"UNK Tokens: {unk_tokens}")
    print(f"UNK Percentage: {unk_tokens / total_tokens * 100:.2f}%")
    
    # Check first few captions
    print("\nSample Captions:")
    for i in range(5):
        print(f"Original: {text_data[i]}")
        seq = sequences[i]
        decoded = []
        for idx in seq:
            word = tokenizer.index_word.get(idx, '<unk>')
            decoded.append(word)
        print(f"Tokenized: {seq}")
        print(f"Decoded: {' '.join(decoded)}")
        print("-" * 20)

if __name__ == "__main__":
    check_data_quality()
