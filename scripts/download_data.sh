#!/usr/bin/env bash
# Downloads the raw datasets into data/raw/ (ignored by git).
#   ESC-50   (Piczak 2015, CC BY-NC 3.0): 2,000 five-second environmental audio clips
#   CIFAR-10 (Krizhevsky 2009): 60,000 32x32 colour images, 10 classes
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
cd data/raw

if [ ! -d ESC-50-master ]; then
  curl -L -o esc50.zip https://github.com/karoldvl/ESC-50/archive/master.zip
  unzip -q esc50.zip && rm esc50.zip
fi

if [ ! -d cifar-10-batches-py ]; then
  curl -L -o cifar10.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  tar xzf cifar10.tar.gz && rm cifar10.tar.gz
fi
echo "Raw data ready in data/raw/"
