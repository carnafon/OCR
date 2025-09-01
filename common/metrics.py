
from typing import List

def levenshtein(a: str, b: str) -> int:
    n, m = len(a), len(b)
    if n==0: return m
    if m==0: return n
    dp = list(range(m+1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            temp = dp[j]
            dp[j] = min(
                dp[j] + 1,
                dp[j-1] + 1,
                prev + (0 if ca==cb else 1)
            )
            prev = temp
    return dp[m]

def cer(preds: List[str], refs: List[str]) -> float:
    assert len(preds)==len(refs)
    num, den = 0, 0
    for p, r in zip(preds, refs):
        num += levenshtein(p, r)
        den += len(r)
    return num/den if den>0 else 0.0

def wer(preds: List[str], refs: List[str]) -> float:
    assert len(preds)==len(refs)
    num, den = 0, 0
    for p, r in zip(preds, refs):
        pw, rw = p.split(), r.split()
        n, m = len(pw), len(rw)
        dp = [[0]*(m+1) for _ in range(n+1)]
        for i in range(n+1): dp[i][0] = i
        for j in range(m+1): dp[0][j] = j
        for i in range(1, n+1):
            for j in range(1, m+1):
                cost = 0 if pw[i-1]==rw[j-1] else 1
                dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
        num += dp[n][m]
        den += m
    return num/den if den>0 else 0.0
