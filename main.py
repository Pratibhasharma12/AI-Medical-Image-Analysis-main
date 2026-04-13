from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluate import evaluate_model
from src.predict import predict_single_image
from src.train import train_pipeline
from src.visualize import save_dataset_preview


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI-Powered Medical Image Analysis System"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/chest_xray"),
        help="Dataset root directory",
    )

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate the model")
    evaluate_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/chest_xray"),
        help="Dataset root directory",
    )
    evaluate_parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/pneumonia_mobilenet.keras"),
        help="Saved Keras model path",
    )

    predict_parser = subparsers.add_parser("predict", help="Run prediction on one image")
    predict_parser.add_argument("--image-path", type=Path, required=True)
    predict_parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/pneumonia_mobilenet.keras"),
        help="Saved Keras model path",
    )

    preview_parser = subparsers.add_parser(
        "preview", help="Save a quick dataset preview montage"
    )
    preview_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/chest_xray"),
        help="Dataset root directory",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        train_pipeline(args.data_dir)
    elif args.command == "evaluate":
        evaluate_model(args.data_dir, args.model_path)
    elif args.command == "predict":
        label, confidence, output_path = predict_single_image(
            args.image_path, args.model_path
        )
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.4f}")
        print(f"Visualization saved to: {output_path}")
    elif args.command == "preview":
        output_path = save_dataset_preview(args.data_dir)
        print(f"Dataset preview saved to: {output_path}")


if __name__ == "__main__":
    main()
