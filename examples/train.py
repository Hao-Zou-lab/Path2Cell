"""用带有两个亚群标注的切片训练模型。"""

import argparse

import Path2Cell as p2c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", help="标注表路径，切片路径以标注表所在目录为准")
    parser.add_argument("--model-dir", default="models", help="保存本次训练结果的目录")
    parser.add_argument("--config", help="亚群名称和训练参数的 YAML 文件")
    args = parser.parse_args()
    p2c.train(args.labels, model_dir=args.model_dir, config_path=args.config, progress=print)


if __name__ == "__main__":
    main()
