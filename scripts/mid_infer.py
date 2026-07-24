import torch, os
class FakeProps:
    major = 9
    minor = 0
    name = "NVIDIA H100 (Spoofed Blackwell)"
torch.cuda.get_device_capability = lambda device=None: (9, 0)
torch.cuda.get_device_properties = lambda device=None: FakeProps()
torch.cuda.get_arch_list = lambda: ["sm_90"]
os.environ["CUDA_FORCE_PTX_JIT"] = "1"
import torch
torch.cuda.get_device_capability = lambda device=None: (9, 0)
torch.cuda.get_arch_list = lambda: ['sm_90']
from nanochat.checkpoint_manager import load_model

device = torch.device("cuda")
print("Loading model...")
model, tokenizer, _ = load_model("mid", device, phase="train", model_tag="d20", step=200)
model.to(device).to(dtype=torch.bfloat16).eval()

print("\nType a math question (or 'q' to quit).")
while True:
    try:
        q = input("\n> ")
        if q.lower() in ['q', 'quit']: break
        
        tokens = tokenizer.encode(f"Question: {q}\nAnswer:")
        if hasattr(tokens, 'ids'): tokens = tokens.ids
        x = torch.tensor(tokens).unsqueeze(0).to(device)
        
        print("Thinking...", end="", flush=True)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(100):
                nxt = torch.argmax(model(x)[:, -1, :], dim=-1).unsqueeze(0)
                if nxt.item() in [0, 50256]: break
                x = torch.cat((x, nxt), dim=1)
                print(".", end="", flush=True)
        
        print("\n\n" + tokenizer.decode(x[0].tolist()) + "\n" + "-"*20)
    except EOFError: 
        break
