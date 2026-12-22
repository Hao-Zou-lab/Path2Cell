"""预测一张切片，使用默认配置或 --config 指定的目标。"""

import argparse

import Path2Cell as p2c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slide", help="切片路径")
    parser.add_argument("--out", default="results", help="结果目录")
    parser.add_argument("--config", help="两个亚群的 YAML 配置")
    parser.add_argument("--model-dir", help="本地权重目录")
    args = parser.parse_args()
    result = p2c.predict(args.slide, args.out, config_path=args.config, model_dir=args.model_dir)
    print(result.scores.to_string(index=False))


if __name__ == "__main__":
    main()
