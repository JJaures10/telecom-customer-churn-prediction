#!/usr/bin/env bash
# Builds a ready-to-push folder for a Hugging Face Docker Space (standalone Streamlit demo).
# Usage: bash scripts/prepare_hf_space.sh <hf_username>/<space_name>
set -euo pipefail
SPACE="${1:?Usage: bash scripts/prepare_hf_space.sh <hf_username>/<space_name>}"
OUT="hf_space"
rm -rf "$OUT" && mkdir -p "$OUT"
cp -r pyproject.toml src configs data app .streamlit "$OUT"/
sed 's/PORT=8501/PORT=7860/; s/EXPOSE 8501/EXPOSE 7860/' app/Dockerfile > "$OUT/Dockerfile"
cat > "$OUT/README.md" <<MD
---
title: Churn Radar
emoji: 📉
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---
Telecom churn prediction demo — source: https://github.com/JJaures10/telecom-customer-churn-prediction
MD
echo "Folder '$OUT' ready. Next:"
echo "  git clone https://huggingface.co/spaces/$SPACE hf_repo"
echo "  cp -r $OUT/. hf_repo/ && cd hf_repo && git add . && git commit -m 'Deploy Churn Radar' && git push"
