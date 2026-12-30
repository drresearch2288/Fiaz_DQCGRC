"""One label per record. The same rule is used for every source.

Normal : the ONLY findings are normal ECG / sinus rhythm
AF     : atrial fibrillation (atrial flutter alone is not counted)
PVC    : ventricular premature beats
BBB    : left or right bundle branch block (incomplete block is not counted)
Records with none, or with two or more, of AF, PVC and BBB are left out,
because the paper's task is single-label. The numbers left out are reported.
"""
import ast

AF = {"164889003"}
PVC = {"427172004", "17338001", "164884008"}
BBB = {"713427006", "733534002", "59118001", "164909002"}
SINUS = {"426783006"}


def _pick(af, pvc, bbb, normal):
    af, pvc, bbb = bool(af), bool(pvc), bool(bbb)
    n = af + pvc + bbb
    if n > 1:
        return -2                      # more than one target class
    if n == 1:
        return 1 if af else 2 if pvc else 3
    return 0 if normal else -1         # -1: no target class


def from_snomed(codes):
    c = {x.strip() for x in codes if x.strip()}
    return _pick(c & AF, c & PVC, c & BBB, c == SINUS) if c else -1


def from_ptbxl(scp_codes):
    c = set(ast.literal_eval(scp_codes))
    return _pick("AFIB" in c, "PVC" in c, c & {"CRBBB", "CLBBB"},
                 "NORM" in c and c <= {"NORM", "SR"})

