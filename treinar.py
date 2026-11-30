"""Treina o modelo e salva em modelos/.  Rode: python treinar.py"""
from modelo import treinar_e_salvar

_, m = treinar_e_salvar()
print("Modelo salvo em modelos/modelo_temperatura.joblib")
for k, v in m.items():
    print(f"  {k}: {v}")
