#!/usr/bin/env bash
# Yayınlanacak dosyaları _site/ altına toplar (CI denemesi ve Pages dağıtımı aynı klasörü kullanır).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
mkdir _site
cp -r index.html .nojekyll public _site/
