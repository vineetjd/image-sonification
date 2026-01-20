import pickle
import tensorflow as tf
from src.captioning.utils import load_tokenizer_from_file

try:
    tokenizer = load_tokenizer_from_file('tokenizer.pkl')
    print("Tokenizer loaded successfully.")
    
    special_tokens = ['<start>', '<end>', '<unk>', '<pad>']
    for token in special_tokens:
        idx = tokenizer.word_index.get(token)
        print(f"Token: '{token}' -> Index: {idx}")
        
    print(f"Vocabulary Size: {len(tokenizer.word_index)}")
    
    # Test tokenization
    test_seq = tokenizer.texts_to_sequences(['<start> a dog <end>'])
    print(f"Test sequence '<start> a dog <end>': {test_seq}")
    
    # Check common words
    common_words = ['child', 'dog', 'dress', 'man', 'woman']
    for word in common_words:
        idx = tokenizer.word_index.get(word)
        count = tokenizer.word_counts.get(word)
        print(f"Word: '{word}' -> Index: {idx}, Count: {count}")
        
    print(f"Tokenizer num_words: {tokenizer.num_words}")
    
except Exception as e:
    print(f"Error: {e}")
