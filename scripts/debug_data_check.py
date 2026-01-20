import pickle
import tensorflow as tf
from src.captioning.utils import load_captions, create_tokenizer

# Load existing tokenizer
try:
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    print("Loaded tokenizer.pkl")
    
    # Check special tokens
    print(f"Index of <unk>: {tokenizer.word_index.get('<unk>')}")
    print(f"Index of <start>: {tokenizer.word_index.get('<start>')}")
    print(f"Index of <end>: {tokenizer.word_index.get('<end>')}")
    print(f"Index of 'a': {tokenizer.word_index.get('a')}")
    print(f"Index of 'dog': {tokenizer.word_index.get('dog')}")
    
    # Test tokenization
    test_caption = "<start> a black dog is running <end>"
    seq = tokenizer.texts_to_sequences([test_caption])[0]
    print(f"\nTest Caption: {test_caption}")
    print(f"Sequence: {seq}")
    print(f"Reversed: {tokenizer.sequences_to_texts([seq])}")
    
    # Check if sequence is all unks (index 1)
    unk_index = tokenizer.word_index.get('<unk>')
    if all(x == unk_index for x in seq):
        print("\nCRITICAL FAIL: Test caption converted entirely to <unk>!")
    else:
        print("\nTokenizer looks OK (not all <unk>).")
        
except FileNotFoundError:
    print("tokenizer.pkl not found!")
