"""Testes rápidos: rode com `python testes.py` (ou pytest)."""
from src.previsao import carregar_modelo, prever, validar

modelo, met = carregar_modelo()

def test_validacao():
    ok, err = validar(3, 80, 1012, 2)
    assert not err and ok["mes"] == 3
    for ruim in [(13, 80, 1012, 2), (3, 150, 1012, 2), (3, 80, 1012, -1), ("abc", 80, 1012, 2),
                 (3, "", 1012, 2), (3, 80, None, 2), (2.5, 80, 1012, 2), (3, "nan", 1012, 2)]:
        _, err = validar(*ruim)
        assert err, ruim

def test_virgula_decimal():
    ok, err = validar("3", "80,5", "1012,3", "2,1")
    assert not err and ok["umidade"] == 80.5

def test_sazonalidade():
    verao, _, _ = prever(modelo, met, 2, 78, 1012, 2.2)
    inverno, _, _ = prever(modelo, met, 8, 78, 1012, 2.2)
    assert verao > inverno + 2

def test_umidade_esfria():
    seco, _, _ = prever(modelo, met, 6, 60, 1012, 2.2)
    umido, _, _ = prever(modelo, met, 6, 95, 1012, 2.2)
    assert seco > umido

def test_aviso_fora_da_faixa():
    _, _, aviso = prever(modelo, met, 6, 78, 1090, 2.2)
    assert aviso

if __name__ == "__main__":
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            f(); print("ok", nome)
