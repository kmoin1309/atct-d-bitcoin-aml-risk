# ATCT-D restricted sensitivity checks

These retrospective checks extend the pipeline in this QRD 2027 release. Install the [project dependencies](../../README.md#installation) and place the three Elliptic CSVs in `data/raw/elliptic/`. Run from the repository root. The commands below write to a temporary directory to preserve the archived JSON files.

    export PYTHONPATH=src:scripts/qrd2027
    runs=$(mktemp -d)
    cp review/restricted-audit/*.py "$runs/"
    for width in 18 48
    do
        for mode in slide expand graph
        do
            python3 "$runs/restricted.py" "$mode" "$width"
        done
    done
    python3 "$runs/origins.py"
    echo "Compare the outputs in $runs with review/restricted-audit/"

The slide job includes the static and warm-start DDM fits. Its training-fold AP values were 0.871579, 0.612713, 0.664636, 0.639120 for 18 columns and 0.893561, 0.650074, 0.751309, 0.700365 for 48. Pooled OOF errors were 0.11494071146245059 and 0.08893280632411067. The two static AP values matched the archived seed-7 RF values. Run times and the original ten-seed results are separate from this single-seed check.

AP pools labeled cases. Macro and weighted recall use all transactions for selection and known illicit cases for recall, with a separate 5% budget in each snapshot. The final two origin windows overlap at snapshot 46. All new analyses are retrospective.
