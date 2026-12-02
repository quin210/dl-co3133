import argparse
from io import BytesIO
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from transformers import CLIPModel, CLIPTokenizer

from data_loader import MEAN, STD, SIZE, make_split, read_aokvqa

ENCODERS = {"b32": "openai/clip-vit-base-patch32", "l14": "openai/clip-vit-large-patch14"}
FEATURES = Path(__file__).resolve().parent.parent / "data" / "aokvqa"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 128

def feature_dir(encoder="b32", crop=False):
    # the main runs use "features"; other encoders or the centre crop get their own folder
    name = "features" + ("" if encoder == "b32" else "_" + encoder) + ("_crop" if crop else "")
    return FEATURES / name

def image_tensor(image_bytes, crop=False):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    if crop:
        # CLIP's own preprocessing: shorter side to 224, then the centre 224 x 224 (keeps the aspect ratio)
        scale = SIZE / min(image.size)
        image = image.resize((max(SIZE, round(image.width * scale)), max(SIZE, round(image.height * scale))), Image.BICUBIC)
        left, top = (image.width - SIZE) // 2, (image.height - SIZE) // 2
        image = image.crop((left, top, left + SIZE, top + SIZE))
    else:
        # same preprocessing as the data loader: squeeze to 224 x 224
        image = image.resize((SIZE, SIZE), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
    return (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)

@torch.inference_mode()
def encode_images(model, images, crop=False, keep_before_last=True):
    # global vector, last tokens and (only for the fine-tune ablation) the input of the last layer
    glob, tokens, before_last = [], [], []
    for start in range(0, len(images), BATCH):
        x = torch.stack([image_tensor(b, crop) for b in images[start:start + BATCH]]).to(DEVICE)
        out = model.vision_model(pixel_values=x, output_hidden_states=keep_before_last)
        glob.append(model.visual_projection(out.pooler_output).half().cpu())
        tokens.append(out.last_hidden_state.half().cpu())
        if keep_before_last:
            before_last.append(out.hidden_states[-2].half().cpu())
    return torch.cat(glob), torch.cat(tokens), torch.cat(before_last) if keep_before_last else None

@torch.inference_mode()
def encode_texts(model, tokenizer, texts, max_len):
    # global vector (512) and the token states (max_len x 512) with their mask
    glob, tokens, masks = [], [], []
    for start in range(0, len(texts), BATCH):
        batch = tokenizer(texts[start:start + BATCH], padding="max_length", truncation=True,
                          max_length=max_len, return_tensors="pt").to(DEVICE)
        out = model.text_model(**batch)
        glob.append(model.text_projection(out.pooler_output).half().cpu())
        tokens.append(out.last_hidden_state.half().cpu())
        masks.append(batch["attention_mask"].bool().cpu())
    return torch.cat(glob), torch.cat(tokens), torch.cat(masks)

def main():
    parser = argparse.ArgumentParser(description="Cache frozen CLIP features for Assignment 3")
    parser.add_argument("--encoder", choices=list(ENCODERS), default="b32")
    parser.add_argument("--crop", action="store_true", help="centre crop instead of squeezing to 224 x 224")
    args = parser.parse_args()
    OUT = feature_dir(args.encoder, args.crop)
    OUT.mkdir(parents=True, exist_ok=True)
    CLIP = ENCODERS[args.encoder]
    df = read_aokvqa()
    manifest = make_split(df)
    df = df.merge(manifest[["question_id", "split"]], on="question_id")
    model = CLIPModel.from_pretrained(CLIP).to(DEVICE).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP)

    # one row per distinct image, questions point to their image by index
    keys = list(dict.fromkeys(df["image_key"]))
    first = df.drop_duplicates("image_key").set_index("image_key")
    start = time.perf_counter()
    # the last-block input is only needed for the fine-tune ablation, which uses the main B/32 features
    keep = args.encoder == "b32" and not args.crop
    v, v_tokens, v_before = encode_images(model, [first.loc[k, "image"] for k in keys], args.crop, keep)
    image_seconds = time.perf_counter() - start
    if args.crop:
        # the text is the same as without the crop, so reuse those files
        torch.save({"v": v, "v_tokens": v_tokens, "v_before_last": v_before}, OUT / "image.pt")
        for name in ("meta.pkl", "text.pt"):
            if not (OUT / name).exists():
                (OUT / name).symlink_to(feature_dir(args.encoder) / name)
        print("images %d | image encoding %.1f s | %s" % (len(keys), image_seconds, OUT))
        return

    questions = list(df["question"])
    choices = [list(c) for c in df["choices"]]
    pairs = ["%s answer: %s" % (q, c) for q, cs in zip(questions, choices) for c in cs]
    lengths = [len(tokenizer(t)["input_ids"]) for t in pairs]
    max_len = min(77, max(lengths))
    start = time.perf_counter()
    q, _, _ = encode_texts(model, tokenizer, questions, max_len)
    c, _, _ = encode_texts(model, tokenizer, [x for cs in choices for x in cs], max_len)
    qc, qc_tokens, qc_mask = encode_texts(model, tokenizer, pairs, max_len)
    text_seconds = time.perf_counter() - start

    n = len(df)
    meta = pd.DataFrame({
        "question_id": df["question_id"].values, "split": df["split"].values,
        "label": df["correct_choice_idx"].astype(int).values,
        "image_index": [keys.index(k) for k in df["image_key"]],
        "question": questions, "choices": choices,
        "direct_answers": list(df["direct_answers"]), "difficult": df["difficult_direct_answer"].astype(bool).values,
    })
    meta.to_pickle(OUT / "meta.pkl")
    torch.save({"v": v, "v_tokens": v_tokens, "v_before_last": v_before}, OUT / "image.pt")
    torch.save({"q": q, "c": c.view(n, 4, -1), "qc": qc.view(n, 4, -1),
                "qc_tokens": qc_tokens.view(n, 4, max_len, -1), "qc_mask": qc_mask.view(n, 4, max_len)}, OUT / "text.pt")
    print("questions %d | images %d | max tokens %d" % (n, len(keys), max_len))
    print("image encoding %.1f s | text encoding %.1f s | device %s" % (image_seconds, text_seconds, DEVICE))

if __name__ == "__main__":
    main()
