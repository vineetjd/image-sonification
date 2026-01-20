import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from samplings import top_p_sampling, temperature_sampling
import random
import os

def load_music_model():
    tokenizer = AutoTokenizer.from_pretrained('sander-wood/text-to-music')
    model = AutoModelForSeq2SeqLM.from_pretrained('sander-wood/text-to-music')
    return tokenizer, model

def generate_abc(text, tokenizer, model, num_tunes=1, max_length=1024, top_p=0.9, temperature=1, seed=None):
    
    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    input_ids = tokenizer(text,
                        return_tensors='pt',
                        truncation=True,
                        max_length=max_length)['input_ids'].to(device)
    
    decoder_start_token_id = model.config.decoder_start_token_id
    eos_token_id = model.config.eos_token_id
    
    if seed is not None:
        random.seed(seed)
        
    tunes = []
    
    for n_idx in range(num_tunes):
        tune = "X:"+str(n_idx+1)+"\n"
        decoder_input_ids = torch.tensor([[decoder_start_token_id]])

        for t_idx in range(max_length):
            if seed != None:
                n_seed = random.randint(0, 1000000)
                random.seed(n_seed)
            else:
                n_seed = None
                
            outputs = model(input_ids=input_ids,
                            decoder_input_ids=decoder_input_ids.to(device))
            
            probs = outputs.logits[0][-1]
            probs = torch.nn.Softmax(dim=-1)(probs).cpu().detach().numpy()
            
            sampled_id = temperature_sampling(probs=top_p_sampling(probs,
                                                                top_p=top_p,
                                                                seed=n_seed,
                                                                return_probs=True),
                                            seed=n_seed,
                                            temperature=temperature)
            
            decoder_input_ids = torch.cat((decoder_input_ids, torch.tensor([[sampled_id]])), 1)
            
            if sampled_id != eos_token_id:
                sampled_token = tokenizer.decode([sampled_id])
                tune += sampled_token
            else:
                tune += '\n'
                break
        tunes.append(tune)
        
    return tunes
