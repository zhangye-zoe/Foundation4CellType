import argparse


def main():
    parser = argparse.ArgumentParser(prog="foundation4cell")
    sub = parser.add_subparsers(dest="task", required=True)

    segment = sub.add_parser("segment", help="Run an upstream nuclei segmentation backend.")
    segment.add_argument("--backend", choices=["hovernet", "cellvit", "cellvitpp", "cellpose"], required=True)
    segment.add_argument("--slide", required=True)
    segment.add_argument("--out", required=True)
    segment.add_argument("--slide-id")
    segment.add_argument("--mpp", type=float)
    segment.add_argument("--native-json", help="Existing CellViT JSON or trusted HoVer-Net DAT.")
    segment.add_argument("--native-mpp", type=float, help="Override native output resolution; omit for level-0 imports.")
    segment.add_argument("--weights")
    segment.add_argument("--repo")
    segment.add_argument("--patched-slide")
    segment.add_argument("--taxonomy")
    segment.add_argument("--cellvit-model", choices=["HIPT", "SAM"], default="SAM")
    segment.add_argument("--device", default="cuda:0")
    segment.add_argument("--gpu", type=int, default=0)
    segment.add_argument("--batch-size", type=int, default=8)
    segment.add_argument("--seg-mpp", type=float, default=.25)
    segment.add_argument("--tile-size", type=int, default=1024)
    segment.add_argument("--halo", type=int, default=128)
    segment.add_argument("--diameter", type=float, default=30.)

    embed = sub.add_parser("embed", help="Extract cell-centered embeddings with a TRIDENT encoder.")
    embed.add_argument("--slide", required=True)
    embed.add_argument("--cells", required=True)
    embed.add_argument("--out", required=True)
    embed.add_argument("--encoder", default="uni_v2")
    embed.add_argument("--mpp", type=float)
    embed.add_argument("--fov", type=float, default=56.)
    embed.add_argument("--batch-size", type=int, default=32)
    embed.add_argument("--checkpoint-every", type=int, default=16,
                       help="Number of inference batches per durable resume checkpoint.")
    embed.add_argument("--device", default="cuda:0")
    embed.add_argument("--allow-relocated-slide", action="store_true")
    embed.add_argument("--hest-root", help="HEST root; auto-detected from wsis/ if omitted.")
    embed.add_argument("--num-workers", type=int, default=4)
    embed.add_argument("--prefetch-factor", type=int, default=2)
    embed.add_argument("--no-pin-memory", action="store_true")
    qc_group = embed.add_mutually_exclusive_group()
    qc_group.add_argument("--qc-only", action="store_true", help="Save crop QC then exit without loading encoder.")
    qc_group.add_argument("--skip-qc", action="store_true", help="Skip automatic pre-inference ROI QC.")
    embed.add_argument("--qc-out")
    embed.add_argument("--qc-n-rois", type=int, default=3)
    embed.add_argument("--qc-roi-um", type=float, default=400.)
    embed.add_argument("--qc-cells-per-roi", type=int, default=8)

    prepare = sub.add_parser(
        "prepare-reference",
        help="Join breast Custom Cell Groups labels to HEST Xenium cell coordinates and create splits.",
    )
    from .reference import add_arguments as add_reference_arguments
    add_reference_arguments(prepare)

    cluster = sub.add_parser("cluster", help="Unsupervised MiniBatch K-Means baseline.")
    cluster.add_argument("--features", nargs="+", required=True)
    cluster.add_argument("--out", required=True)
    cluster.add_argument("--seed", type=int, default=42)
    cluster.add_argument("--k", type=int)
    cluster.add_argument("--labels", help="Optional annotations.parquet for held-out ARI/NMI evaluation.")

    train = sub.add_parser("train", help="Train a supervised cell classifier.")
    train.add_argument("--features", nargs="+", required=True)
    train.add_argument("--labels", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--method", choices=["linear", "knn", "sgd"], default="linear")
    train.add_argument("--c-values", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    train.add_argument("--k", type=int, default=20)
    train.add_argument("--alpha", type=float, default=0.0001)

    predict = sub.add_parser("predict", help="Apply a saved supervised classifier.")
    predict.add_argument("--features", nargs="+", required=True)
    predict.add_argument("--out", required=True)
    predict.add_argument("--model", required=True)

    quick = sub.add_parser(
        "quick-train",
        help="Fast CellViT-Xenium polygon matching and UNI-v2 training from completed embedding checkpoints.",
    )
    from .quick_train import add_arguments as add_quick_arguments
    add_quick_arguments(quick)

    args = parser.parse_args()
    if args.task == "segment":
        from .segment import run
        run(args)
    elif args.task == "embed":
        from .embed import run
        run(args)
    elif args.task == "prepare-reference":
        from .reference import run
        run(args)
    elif args.task == "quick-train":
        from .quick_train import run
        run(args)
    else:
        from . import classify
        getattr(classify, args.task)(args)


if __name__ == "__main__":
    main()
