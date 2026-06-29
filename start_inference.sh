#!/bin/bash
while true; do
  echo "[$(date)] Running geometric inference..."
  python3 /volume/geometric_inference.py 2>&1 | tee -a /volume/inference.log

  # Copy all outputs to UI public dir
  for ext in ply txt; do
    cp /data/midfusion_output/*."$ext" /volume/ui/public/ 2>/dev/null
  done
  cp /data/midfusion_output/geometric_world_model.json /volume/ui/public/ 2>/dev/null

  echo "[$(date)] Inference cycle complete. Sleeping 5s..."
  sleep 5
done
