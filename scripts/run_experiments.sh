#!/bin/bash
# Exp.1 conduite seule, Exp.2 conduite+classe, Exp.3 classe seule, pour 3 architectures
for arch in resnet50 mobilenet_v2 efficientnet_b0; do
  python src/train.py --architecture $arch --contexts driving --run-name exp1_${arch}
  python src/train.py --architecture $arch --contexts driving,classroom --run-name exp2_${arch}
  python src/train.py --architecture $arch --contexts classroom --run-name exp3_${arch}
done
