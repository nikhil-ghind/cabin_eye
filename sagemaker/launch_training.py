"""Launch a SageMaker training job."""
import argparse
import boto3
import sagemaker
from sagemaker.pytorch import PyTorch


def launch(args):
    session = sagemaker.Session(boto_session=boto3.Session(region_name=args.region))
    role = args.role or sagemaker.get_execution_role()

    estimator = PyTorch(
        entry_point="train_entry.py",
        source_dir=".",
        role=role,
        framework_version="2.1",
        py_version="py311",
        instance_type=args.instance_type,
        instance_count=1,
        hyperparameters={
            "model_type":  args.model_type,
            "epochs":      args.epochs,
            "batch_size":  args.batch_size,
            "lr":          args.lr,
            "num_classes": args.num_classes,
        },
        output_path=f"s3://{args.s3_bucket}/cabin_eye/output",
        sagemaker_session=session,
    )

    estimator.fit({
        "train": f"s3://{args.s3_bucket}/cabin_eye/data/train",
        "val":   f"s3://{args.s3_bucket}/cabin_eye/data/val",
    }, job_name=f"cabin-eye-{args.model_type}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type",     default="faster_rcnn")
    parser.add_argument("--instance_type",  default="ml.g4dn.xlarge")
    parser.add_argument("--epochs",         type=int,   default=50)
    parser.add_argument("--batch_size",     type=int,   default=8)
    parser.add_argument("--lr",             type=float, default=0.001)
    parser.add_argument("--num_classes",    type=int,   default=4)
    parser.add_argument("--s3_bucket",      required=True)
    parser.add_argument("--role",           default=None)
    parser.add_argument("--region",         default="us-east-1")
    launch(parser.parse_args())
