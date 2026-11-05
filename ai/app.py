
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import gradio as gr

from medforge.inference import MedForgePredictor

AI_ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = AI_ROOT / "medforge_multitask_best.pth"


@lru_cache(maxsize=1)
def get_predictor(checkpoint: str) -> MedForgePredictor:
    return MedForgePredictor(checkpoint=checkpoint or None)


def analyze(image, checkpoint_path: str):
    if image is None:
        raise gr.Error("Upload an MRI slice first.")

    predictor = get_predictor(checkpoint_path.strip() if checkpoint_path else "")
    result = predictor.predict(image)

    tumor_label = "Tumor detected" if result.has_tumor else "No tumor detected"
    auth_label = "AI-generated scan" if result.is_fake else "Real scan"

    summary = (
        f"### Analysis result\n\n"
        f"**Scan type:** {auth_label}\n\n"
        f"**Tumor status:** {tumor_label}"
    )
    return (
        summary,
        result.original,
        result.segmentation_overlay,
    )


def build_ui(default_checkpoint: str) -> gr.Blocks:
    with gr.Blocks(title="MedShield AI") as demo:
        gr.Markdown(
            """
            # MedShield AI
            Upload a brain MRI slice to see whether it is real or AI-generated,
            whether a tumor is present, and where the tumor appears.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="MRI slice", height=320)
                ckpt_in = gr.State(default_checkpoint)
                run_btn = gr.Button("Analyze", variant="primary")
                summary = gr.Markdown()

            with gr.Column(scale=2):
                with gr.Row():
                    out_orig = gr.Image(label="Input", height=260)
                    out_tumor = gr.Image(
                        label="Tumor highlighted in red",
                        height=260,
                    )

        run_btn.click(
            fn=analyze,
            inputs=[image_in, ckpt_in],
            outputs=[summary, out_orig, out_tumor],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="MedShield multi-task Gradio app")
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CKPT if DEFAULT_CKPT.exists() else ""),
        help="Path to medforge_multitask_best.pth",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_ui(args.checkpoint)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
