
"""Placeholder de integración KenLM.
Para usarlo: compila kenlm y genera un .arpa/.bin. Aquí provee funciones
stub para re-scoring de secuencias n-best.
"""
from typing import List

def rescore_with_lm(nbest: List[str], lm_path: str) -> str:
    # TODO: implementar con python bindings de kenlm
    return nbest[0] if nbest else ''
