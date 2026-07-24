import re

fname = 'nanochat/gpt.py'
with open(fname, 'r') as f:
    content = f.read()

# 1. Define the Standard MLP class that your checkpoint expects
standard_mlp = """
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x
"""

# 2. Replace the MHC/Gated MLP definition entirely
# This regex removes the old class and inserts the new one
content = re.sub(r'class (?:MHCMlp|MLP)\(nn\.Module\):.*?return .*?\n', standard_mlp + '\n', content, flags=re.DOTALL)

# 3. Ensure the Block class instantiates 'MLP' instead of 'MHCMlp'
content = content.replace('self.mlp = MHCMlp(config)', 'self.mlp = MLP(config)')

# 4. Fix weight initialization to match standard Linear layers
init_pattern = r'def _init_weights\(self, module\):.*?def'
new_init = """def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def"""
content = re.sub(init_pattern, new_init, content, flags=re.DOTALL)

with open(fname, 'w') as f:
    f.write(content)
print("Successfully aligned architecture with d20 checkpoint weights.")
