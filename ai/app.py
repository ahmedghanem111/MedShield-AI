"""MedShield Gradio demo for multi-task MRI analysis."""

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

    tumor_label = "Tumor detected" if result.has_tumor else "No tumor"
    auth_label = "AI / synthetic" if result.is_fake else "Real scan"

    summary = (
        f"**Decision:** {result.decision}\n\n"
        f"**Tumor:** {tumor_label} ({result.p_tumor:.1%})\n\n"
        f"**Authenticity:** {auth_label} ({result.p_fake:.1%} fake probability)\n\n"
        f"**Thresholds:** tumor≥{predictor.thr_tumor:.2f}, fake≥{predictor.thr_fake:.2f} "
        f"(tumor also positive if segmentation finds a solid lesion)\n\n"
        f"**Weights:** `{predictor.checkpoint_path.name}`"
    )
    return (
        summary,
        result.original,
        result.tumor_overlay,
        result.authenticity_overlay,
        result.segmentation_overlay,
    )


def build_ui(default_checkpoint: str) -> gr.Blocks:
    with gr.Blocks(title="MedShield AI") as demo:
        gr.Markdown(
            """
            # MedShield AI
            Upload a brain MRI slice to run multi-task analysis:
            tumor presence, authenticity (real vs AI-generated), and localization overlay.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="MRI slice", height=320)
                ckpt_in = gr.Textbox(
                    value=default_checkpoint,
                    label="Checkpoint path",
                    info="Defaults to medforge_multitask_best.pth",
                )
                run_btn = gr.Button("Analyze", variant="primary")
                summary = gr.Markdown()

            with gr.Column(scale=2):
                with gr.Row():
                    out_orig = gr.Image(label="Input", height=260)
                    out_tumor = gr.Image(label="Tumor attention", height=260)
                with gr.Row():
                    out_auth = gr.Image(label="Authenticity attention", height=260)
                    out_seg = gr.Image(label="Segmentation overlay", height=260)

        run_btn.click(
            fn=analyze,
            inputs=[image_in, ckpt_in],
            outputs=[summary, out_orig, out_tumor, out_auth, out_seg],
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
