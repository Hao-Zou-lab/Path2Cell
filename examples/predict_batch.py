"""批量预测一个目录或多张切片，失败记录保存在 failed_slides.csv。"""

import argparse

import Path2Cell as p2c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slides", nargs="+", help="目录或切片路径列表")
    parser.add_argument("--out", default="results", help="批量结果目录")
    parser.add_argument("--config", help="两个亚群的 YAML 配置")
    parser.add_argument("--model-dir", help="本地权重目录")
    args = parser.parse_args()
    batch = p2c.predict_batch(args.slides, args.out, config_path=args.config, model_dir=args.model_dir)
    print(batch["summary"].to_string(index=False))
    if batch["failures"]:
        raise SystemExit(
            f"有 {len(batch['failures'])} 张切片处理失败，详见 {batch['out_dir'] / 'failed_slides.csv'}"
        )


if __name__ == "__main__":
    main()
