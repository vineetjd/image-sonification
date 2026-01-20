import pickle
import tensorflow as tf
from src.captioning.utils import load_captions, create_tokenizer, load_tokenizer_from_file
from src.config import CAPTIONS_PATH

def debug_vocab():
    print("Loading tokenizer...")
    try:
        tokenizer = load_tokenizer_from_file('tokenizer.pkl')
    except:
        print("Tokenizer not found!")
        return
        
    print(f"Vocabulary Size: {len(tokenizer.word_index)}")
    print(f"Num Words (top_k): {tokenizer.num_words}")
    
    special_tokens = ['<pad>', '<unk>', '<start>', '<end>']
    print("\nSpecial Token Indices:")
    for token in special_tokens:
        idx = tokenizer.word_index.get(token)
        print(f"  {token}: {idx}")
        
    print("\nChecking first 10 words in index:")
    for i in range(1, 11):
        word = tokenizer.index_word.get(i)
        print(f"  {i}: {word}")
        
    # Check if <start> is within top_k
    start_idx = tokenizer.word_index.get('<start>')
    if start_idx and start_idx > tokenizer.num_words:
        print(f"\nWARNING: <start> index ({start_idx}) is greater than num_words ({tokenizer.num_words})!")
        print("This means <start> is being treated as <unk> during tokenization!")
    else:
        print(f"\n<start> index ({start_idx}) is within num_words limit.")

if __name__ == "__main__":
    debug_vocab()
