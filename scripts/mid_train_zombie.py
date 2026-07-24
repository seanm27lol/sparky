import torch
import os
from datasets import load_dataset
from itertools import cycle
from nanochat.checkpoint_manager import load_model, save_checkpoint

# 1. SETUP
device = torch.device("cuda")
model_tag = "d20"
start_step = 0
num_steps = 200
micro_batch = 4
seq_len = 2048
vocab_limit = 65535 

save_dir = f"/home/seanjazm27/.cache/nanochat/mid_checkpoints/{model_tag}"
os.makedirs(save_dir, exist_ok=True)

print(f"--- ZOMBIE TRAINER (SAFE TARGETS) STARTING ---")

# 2. LOAD MODEL
print("Loading model...")
model, tokenizer, meta = load_model("base", device, phase="train", model_tag=model_tag, step=start_step)

# FORCE BFLOAT16
print("Converting model to BFloat16...")
model.to(device)
model = model.to(dtype=torch.bfloat16)

# 3. SETUP OPTIMIZER
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))

# 4. LOAD DATA
print("Loading GSM8K...")
ds = load_dataset("openai/gsm8k", "main", split="train")

def infinite_data_gen():
    iterator = cycle(ds)
    while True:
        bx, by = [], []
        for _ in range(micro_batch):
            item = next(iterator)
            
            # Format
            text = f"Question: {item['question']}\nAnswer: {item['answer']}<|endoftext|>"
            
            tokens = tokenizer.encode(text)
            if hasattr(tokens, 'ids'): tokens = tokens.ids
            if len(tokens) > seq_len + 1: tokens = tokens[:seq_len + 1]
            
            x_list = tokens[:-1]
            y_list = tokens[1:]
            
            while len(x_list) < seq_len:
                x_list.append(0)
                y_list.append(0) # <--- CHANGED FROM -100 TO 0

            # Convert to Tensor
            t_x = torch.tensor(x_list, dtype=torch.long)
            t_y = torch.tensor(y_list, dtype=torch.long)
            
            # PARANOID CLAMP (Inputs Only)
            t_x = torch.clamp(t_x, min=0, max=vocab_limit)
            
            # SAFE TARGETS
            # We enforce that targets are ALSO 0-65535. No negatives allowed.
            t_y = torch.clamp(t_y, min=0, max=vocab_limit)
                
            bx.append(t_x)
            by.append(t_y)
            
        yield torch.stack(bx).to(device), torch.stack(by).to(device)

data_loader = infinite_data_gen()

# 5. TRAINING LOOP
print("--- STARTING TRAINING LOOP ---")
model.train()

for i in range(1, num_steps + 1):
    optimizer.zero_grad()
    
    x, y = next(data_loader)
    
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = model(x, y)
    
    if torch.isnan(loss):
        print(f"WARNING: NaN Loss at step {i}")
        continue
        
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    print(f"Step {i:03d}/{num_steps} | Loss: {loss.item():.4f}")

    if i % 20 == 0:
        print(f"Saving step {i}...")
        meta['step'] = i
        save_checkpoint(save_dir, i, model.state_dict(), optimizer.state_dict(), meta)

print("--- TRAINING COMPLETE ---")
