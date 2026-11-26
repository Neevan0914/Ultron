"""Export a trained Ultron checkpoint to ONNX so the desktop app can run it without PyTorch.

    python export_onnx.py --checkpoint checkpoints/ultron.pt --out app/ultron.onnx

The subjects the model knows and its image size are stored in the ONNX file's metadata,
so the .onnx file is all the app needs.
"""

import argparse
import json
from pathlib import Path

import torch

from ultron.model import UNet


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ultron.pt"))
    p.add_argument("--out", type=Path, default=Path("app/ultron.onnx"))
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = UNet(**ckpt["config"])
    model.load_state_dict(ckpt["ema"])  # the EMA weights make the cleanest images
    model.eval()

    size = ckpt["config"]["image_size"]
    x = torch.randn(2, 3, size, size)
    t = torch.tensor([10, 500])
    labels = torch.tensor([0, ckpt["config"]["num_classes"]])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (x, t, labels), str(args.out),
        input_names=["x", "t", "labels"], output_names=["noise"],
        dynamic_axes={"x": {0: "batch"}, "t": {0: "batch"}, "labels": {0: "batch"}, "noise": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    import onnx

    m = onnx.load(str(args.out))
    meta = {
        "class_names": json.dumps(ckpt["class_names"]),
        "image_size": str(size),
        "timesteps": "1000",
        "epochs_trained": str(ckpt.get("epoch", "")),
    }
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, str(args.out))

    # Check the exported model gives the same answer as PyTorch.
    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    x = torch.randn(5, 3, size, size)
    t = torch.randint(0, 1000, (5,))
    labels = torch.randint(0, ckpt["config"]["num_classes"] + 1, (5,))
    with torch.no_grad():
        ref = model(x, t, labels).numpy()
    got = sess.run(None, {"x": x.numpy(), "t": t.numpy(), "labels": labels.numpy()})[0]
    err = abs(ref - got).max()
    print(f"Exported {args.out} ({args.out.stat().st_size / 1e6:.1f} MB), max difference vs PyTorch: {err:.2e}")
    if err > 1e-3:
        raise SystemExit("ONNX output doesn't match PyTorch!")


if __name__ == "__main__":
    main()
