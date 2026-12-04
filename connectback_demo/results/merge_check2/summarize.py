import pandas as pd
d = pd.read_json("results/merge_check2/merge.jsonl", lines=True)
print("records", len(d), "first-model (cex=0)", int((d.cex == 0).sum()), "after counterexample", int((d.cex > 0).sum()))
print("singles cached by filter:", d.singles_cached.value_counts().to_dict())
y = d[d.bounds_equal.notna()]
print("compared:", len(y), "bounds_equal", y.bounds_equal.value_counts().to_dict())
print("coupled_equal", y.coupled_equal.value_counts().to_dict(), "acc_lower_equal", y.acc_lower_equal.value_counts().to_dict())
if "fresh_looser" in y:
    z = y[y.fresh_looser.notna()]
    print("joint looser:", int((z.fresh_looser > 0).sum()), "joint tighter:", int((z.fresh_tighter > 0).sum()), "of", len(z))
if "diff_rows" in y:
    z = y[y.diff_rows.notna() & (y.bounds_equal == False)]
    print("diff rows:", z.diff_rows.astype(str).value_counts().to_dict())
for col in ("all_diffs_redundant", "all_diffs_redundant_1cm"):
    if col in y:
        z = y[y[col].notna() & (y.bounds_equal == False)]
        print(col, z[col].value_counts().to_dict(), "of", len(z))
if "min_bound_minus_sT" in y:
    print("min(bound - s_T) over differing steps:", y.min_bound_minus_sT.dropna().describe().round(4).to_dict())
if "singles_same_as_filter" in y:
    print("full-model singles equal filter singles:", y.singles_same_as_filter.dropna().astype(str).value_counts().to_dict())
