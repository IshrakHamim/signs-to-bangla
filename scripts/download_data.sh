#!/bin/bash
# Download BdSLW60 anonymously from Kaggle and unzip into data/raw/. Resumable.
set -e
cd "$(dirname "$0")/.."
[ -f data/raw/.extracted ] && { echo "Dataset already in data/raw."; exit 0; }
mkdir -p data/raw
curl -L -C - --retry 10 -o data/raw/bdslw60.zip https://www.kaggle.com/api/v1/datasets/download/hasaniut/bdslw60
unzip -q -o data/raw/bdslw60.zip -d data/raw && touch data/raw/.extracted && rm -f data/raw/bdslw60.zip
