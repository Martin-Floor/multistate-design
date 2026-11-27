"""Engine-free reading of Rosetta score and silent-file SCORE records.

This module is deliberately free of structural-engine and packaging-resource
imports: it needs only numpy and pandas. It is the supported import path for
reading saved score records without a licensed PyRosetta installation, and it
is imported eagerly by the package, so ``multistate_design.readScoreFile`` and
``multistate_design._scorefiles.readScoreFile`` both work with no engine
present. ``multistate_design._analysis.readScoreFile`` re-exports this same
function, so existing callers keep working unchanged.

The parsing behaviour is unchanged from the version that lived in _analysis.py:
the function below was moved, not rewritten.
"""

import numpy as np
import pandas as pd


def readScoreFile(
    score_file,
    rewrite_score_file=False,
    count_entries=False,
    remove=["score"],
    remove_last_tag_index=False,
    keep_duplicate_rows=False,
    normalise_total_score=False,
):
    """Read Rosetta SCORE records into a pandas DataFrame.

    score_file is the score or silent-file path. With rewrite_score_file=True
    and a .out input, write the SCORE lines to the corresponding .sc file.
    count_entries=True returns the number of SCORE records following the
    header instead of the table. remove specifies score columns to discard;
    remove_last_tag_index strips the last underscore-separated tag component.

    With keep_duplicate_rows=True, retain all parsed model score rows. The
    default False removes identical score vectors by column values, irrespective
    of the description index. The GA reader uses True to preserve distinct
    sequence records for key-based association. With normalise_total_score=True,
    use the Rosetta score column as total_score only when total_score is absent,
    before applying remove. An explicit total_score takes precedence. Any
    retained total_score must contain finite real numeric values in this mode.

    Return a description-indexed DataFrame, an integer when counting entries,
    or None if the file lacks a description header.
    """

    scores = {}
    terms = []
    if rewrite_score_file:
        lines = []
    if count_entries:
        count = 0

    with open(score_file) as sf:
        for l in sf:
            if l.startswith("SCORE"):
                if rewrite_score_file:
                    lines.append(l)
                if terms == []:
                    terms = l.strip().split()
                    for t in terms:
                        if t == "SCORE:":
                            continue
                        scores[t] = []
                else:
                    if count_entries:
                        count += 1
                        continue
                    i = 0
                    for t in terms:
                        value = l.strip().split()[i]
                        if value == "SCORE:" or value == t:
                            i += 1
                            continue
                        if value == "\x00":
                            i += 1
                            value = l.strip().split()[i]
                        try:
                            scores[t].append(float(value))
                        except:
                            scores[t].append(value)
                        i += 1

    # Skip files missing headers
    if "description" not in terms:
        return

    if count_entries:
        return count

    # Some Rosetta score files name the total score simply "score".
    if normalise_total_score and "total_score" not in scores and "score" in scores:
        scores["total_score"] = scores["score"]

    # Remove score entries
    if remove == None:
        remove = []
    for s in remove:
        if s in scores:
            del scores[s]

    # Remove last index appended to description tags
    if remove_last_tag_index:
        new_description = []
        for s in scores["description"]:
            new_description.append("_".join(s.split("_")[:-1]))
        scores["description"] = new_description

    scores = pd.DataFrame(scores)
    scores = scores.set_index("description")

    # Check for misplaced scores
    float_mask = np.array([isinstance(i, float) for i in scores.index])
    if any(float_mask):
        scores = scores[~float_mask]

    scores = scores.sort_index()
    if normalise_total_score and "total_score" in scores:
        values = scores["total_score"]
        if (not pd.api.types.is_numeric_dtype(values)
                or pd.api.types.is_bool_dtype(values)
                or pd.api.types.is_complex_dtype(values)
                or not np.isfinite(values.to_numpy(dtype=float)).all()):
            raise ValueError("invalid total_score value in %s: expected finite real numbers"
                             % score_file)
    if not keep_duplicate_rows:
        # Compare score column values, independently of the description index.
        scores.drop_duplicates(inplace=True)

    if rewrite_score_file:
        with open(score_file.replace(".out", ".sc"), "w") as sf:
            for line in lines:
                sf.write(line)
    return scores
