"""Verify the pinned assets before loading the published checkpoint and using the recorded inference code."""
import subprocess
import depthfm_infer as impl


if __name__ == "__main__":
    impl.VAE = impl.ROOT / "sources/checkpoints/depthfm-vae"
    assert impl.digest(impl.CHECKPOINT) == "8364b475b52584ba31867a88e4b66b56d857f7f54e2772ca5d999417f33fdd3d"
    assert impl.digest(impl.VAE / "config.json") == "786a7d21647ddea6a04b9675c03d3cb45e90a2f3c6da5fbda2c54ade040036de"
    assert subprocess.check_output(["git","-C",str(impl.REPO),"rev-parse","HEAD"],text=True).strip() == "da632c8118e41cc64ca191a13314e2db1a7722d9"
    impl.main()

