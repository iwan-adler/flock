#!/bin/sh
# Download MNIST into data/ (four gzip files, ~11 MB).
set -e
mkdir -p "$(dirname "$0")/../data"
cd "$(dirname "$0")/../data"
base=https://storage.googleapis.com/cvdf-datasets/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  [ -f "$f" ] || { curl -fsSL "$base/$f.gz" | gunzip > "$f"; echo "fetched $f"; }
done
