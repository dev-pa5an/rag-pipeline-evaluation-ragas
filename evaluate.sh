#!/bin/bash

set -e

echo "Starting RAG evaluation..."

for i in {0..3}
do
    echo ""
    echo "======================================"
    echo "Evaluating dataset index: $i"
    echo "======================================"

    python evaluate.py --index "$i"

done

echo ""
echo "All evaluations completed!"