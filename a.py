import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="", help="model.yaml path")
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    print(args.cfg)