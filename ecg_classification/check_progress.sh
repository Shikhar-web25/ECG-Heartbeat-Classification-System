#!/bin/bash
# Quick script to check training progress

echo "=========================================="
echo "ECG TRAINING PROGRESS MONITOR"
echo "=========================================="
echo ""

# Check if training is running
if ps aux | grep -v grep | grep "python train.py" > /dev/null; then
    echo "✓ Training is RUNNING"
else
    echo "✗ Training is NOT running (either finished or not started)"
fi

echo ""
echo "Last 30 lines of training log:"
echo "------------------------------------------"
tail -30 /app/ecg_classification/training_output.log 2>/dev/null || echo "No log file yet"

echo ""
echo "------------------------------------------"
echo "Generated files so far:"
echo "------------------------------------------"
echo "EDA Plots:"
ls -lh /app/ecg_classification/outputs/eda_plots/ 2>/dev/null | tail -n +2 || echo "  None yet"

echo ""
echo "Trained Models:"
ls -lh /app/ecg_classification/models/*.pkl 2>/dev/null | tail -n +2 || echo "  None yet"
ls -lh /app/ecg_classification/models/*.h5 2>/dev/null | tail -n +2 || echo "  None yet"

echo ""
echo "Evaluation Results:"
ls -lh /app/ecg_classification/outputs/evaluation_results/ 2>/dev/null | tail -n +2 || echo "  None yet"

echo ""
echo "=========================================="
echo "To check again, run: bash check_progress.sh"
echo "=========================================="
