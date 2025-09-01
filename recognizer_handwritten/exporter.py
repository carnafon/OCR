
import argparse, torch
from recognizer_handwritten.models.htr_ctc import HTRNet

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()

ckpt = torch.load(args.ckpt, map_location='cpu')
alphabet = list(ckpt.get('alphabet'))
num_classes = len(alphabet)+1
model = HTRNet(num_classes)
model.load_state_dict(ckpt['model'])
model.eval()

dummy = torch.randn(1,1,48,192)
torch.onnx.export(model, dummy, args.out, input_names=['input'], output_names=['log_probs'],
                  dynamic_axes={'input': {0:'batch'}, 'log_probs': {1:'batch'}}, opset_version=13)
print('Exportado ONNX a', args.out)
