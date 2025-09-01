
from common.metrics import cer, wer

def test_metrics():
    preds = ['hola mundo', 'kaixo']
    refs = ['hola mundo', 'kaixo']
    assert cer(preds, refs)==0.0
    assert wer(preds, refs)==0.0
