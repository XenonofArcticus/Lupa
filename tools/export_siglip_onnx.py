"""Export a fixed-resolution SigLIP 2 checkpoint into the model files embedding.py loads.

  image_encoder.onnx    pixel_values (n, 3, S, S) -> image_embeds (n, D): get_image_features, not normalised
  text_encoder.onnx     inputs_embeds (n, 64, W) -> text_embeds (n, D): the text tower after its token lookup
  token_embeddings.npy  the text tower's (vocab, W) token table: inputs_embeds = table[input_ids]
  tokenizer.json        copied from the checkpoint

The token table stays outside the ONNX graph. For the larger models it alone is 1 GB, which would push the text
encoder past protobuf's 2 GB file limit; as a plain array, clients memory-map it and read only the rows a query uses.
Needs the reference environment (torch, transformers, onnx, onnxscript; see tools/hf_reference.py).
Gate afterwards: tools/hf_reference.py, then tools/compare_reference.py.

Usage: python tools/export_siglip_onnx.py MODEL REVISION OUT_DIR
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel

name, revision, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
model = AutoModel.from_pretrained(name, revision=revision, dtype=torch.float32).eval()
text = model.text_model


class ImageTower(torch.nn.Module):
    def forward(self, pixel_values):
        return model.get_image_features(pixel_values=pixel_values)


class TextTower(torch.nn.Module):
    """SiglipTextTransformer.forward from its token lookup on: positions, encoder, final norm, last token, head."""
    def forward(self, inputs_embeds):
        positions = text.embeddings.position_ids[:, :inputs_embeds.shape[1]]
        hidden = text.encoder(inputs_embeds=inputs_embeds + text.embeddings.position_embedding(positions))
        return text.head(text.final_layer_norm(hidden.last_hidden_state)[:, -1, :])


size, width = model.config.vision_config.image_size, model.config.text_config.hidden_size
length = text.embeddings.position_ids.shape[1]
for module, file, sample, inp, outp in [
        (ImageTower(), "image_encoder.onnx", torch.zeros(2, 3, size, size), "pixel_values", "image_embeds"),
        (TextTower(), "text_encoder.onnx", torch.zeros(2, length, width), "inputs_embeds", "text_embeds")]:
    path = out / file
    with torch.no_grad():
        torch.onnx.export(module, (sample,), str(path), input_names=[inp], output_names=[outp],
                          dynamic_axes={inp: {0: "n"}, outp: {0: "n"}}, dynamo=True, external_data=True)
    graph = onnx.load(str(path))                                 # pulls in the external weights
    path.with_name(file + ".data").unlink(missing_ok=True)
    onnx.save(graph, str(path))                                  # one self-contained file (each tower < 2 GB)
np.save(out / "token_embeddings.npy", text.embeddings.token_embedding.weight.detach().numpy().astype(np.float32))
shutil.copyfile(hf_hub_download(name, "tokenizer.json", revision=revision), out / "tokenizer.json")
for file in ("image_encoder.onnx", "text_encoder.onnx", "token_embeddings.npy", "tokenizer.json"):
    data = (out / file).read_bytes()
    print(f"{file}: {len(data):,} bytes sha256 {hashlib.sha256(data).hexdigest()}")
