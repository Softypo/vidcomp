"""Encode the AI body movement's motion descriptions for engines/motion/prompts.safetensors.

A developer tool, not part of the install: vidcomp ships the encoded prompts, so users
never download LTX-Video's 19 GB T5 text encoder. Prompts already in the file are kept
exactly as they are (avatars made with them keep their loops); new ones are added.

    python scripts/encode_prompts.py ENCODER_DIR [--redo name,name]

ENCODER_DIR holds the text_encoder and tokenizer folders of Lightricks/LTX-Video. Run it
with a Python that has torch, transformers, safetensors, sentencepiece and protobuf
(for example engines/motion's, with the last two added on PYTHONPATH). It runs on the
processor and takes about 5 minutes, mostly loading the encoder.
"""
from __future__ import annotations

import os
import sys
import time

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engines", "motion", "prompts.safetensors")

PROMPTS = {
    "calm": ("The person stays in place and breathes calmly: the chest rises and falls slowly, the shoulders lift "
             "slightly, the hands and arms move a little. The head stays still and keeps looking at the camera. "
             "Static camera, steady shot, the background does not move, same lighting."),
    "breathe": ("The person takes slow deep breaths: the chest visibly expands and falls, the shoulders rise and "
                "sink, the arms and hands shift a little with each breath, the clothes move softly. The head stays "
                "in the same place, looking at the camera. Static camera on a tripod, the background is still."),
    "sway": ("The person is alive and relaxed: breathing visibly, the body sways gently, the shoulders move, the "
             "arms and hands make small natural movements, the clothes and hair move slightly. The head stays in "
             "place facing the camera. Static camera on a tripod, the background is still, no zoom, no cuts."),
    "gesture": ("A small relaxed hand gesture: one hand lifts a few centimetres, opens and turns slightly, then "
                "lowers back to where it was. The other hand stays where it is. The chest breathes calmly. "
                "Static camera on a tripod, the background is still."),
    # what the model is steered away from when the prompt strength (CFG) is above 1
    "negative": ("The camera moves, zooms or pans, the whole picture shifts, a scene change or cut, new objects "
                 "appear, the person picks something up, the head turns, tilts or moves, the hands touch the face "
                 "or hair, the arms are raised above the shoulders, waving, the person turns away, worst quality, "
                 "inconsistent motion, blurry, jittery, distorted"),
}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import T5EncoderModel, T5TokenizerFast
    src = sys.argv[1]
    redo = set(sys.argv[sys.argv.index("--redo") + 1].split(",")) if "--redo" in sys.argv else set()
    tensors, meta = {}, {}
    if os.path.isfile(OUT):
        with safe_open(OUT, "pt") as f:
            meta = dict(f.metadata() or {})
            tensors = {k: f.get_tensor(k) for k in f.keys()}
    todo = {n: t for n, t in PROMPTS.items() if n in redo or f"{n}.embeds" not in tensors}
    if not todo:
        print("nothing to encode: every prompt is already in", OUT)
        return
    t0 = time.time()
    tok = T5TokenizerFast.from_pretrained(os.path.join(src, "tokenizer"))
    enc = T5EncoderModel.from_pretrained(os.path.join(src, "text_encoder"), torch_dtype=torch.bfloat16).eval()
    print(f"encoder loaded in {time.time() - t0:.0f} s", flush=True)
    with torch.no_grad():
        for name, text in todo.items():
            t = tok([text], padding="max_length", max_length=128, truncation=True, add_special_tokens=True,
                    return_tensors="pt")
            e = enc(t.input_ids, attention_mask=t.attention_mask)[0]
            tensors[f"{name}.embeds"] = e.to(torch.bfloat16).contiguous()
            tensors[f"{name}.mask"] = t.attention_mask.to(torch.int64).contiguous()
            meta[name] = text
            print(f"{name}: {int(t.attention_mask.sum())} tokens", flush=True)
    save_file(tensors, OUT + ".tmp", metadata=meta)
    os.replace(OUT + ".tmp", OUT)
    print(f"saved {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
