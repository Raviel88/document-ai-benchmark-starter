
import torch

# 1. Informations sur le GPU
print("PyTorch:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA n'est pas disponible")

print("GPU:", torch.cuda.get_device_name(0))

# 2. Créer deux matrices directement sur le GPU
a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

# 3. Multiplier les matrices
c = a @ b

# 4. Attendre la fin du calcul GPU
torch.cuda.synchronize()

# 5. Afficher le résultat
print("Résultat:", c.shape)
print("Calcul terminé sur le GPU !")

# 6. Afficher la mémoire utilisée
print(
    "VRAM utilisée:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)
