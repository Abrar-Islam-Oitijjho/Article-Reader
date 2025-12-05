import Levenshtein as lev

def cer(pred, gt):
    # character error rate
    if not gt:
        return None
    ed = lev.distance(pred, gt)
    return ed / max(1, len(gt))

def wer(pred, gt):
    # word error rate (simple)
    if not gt:
        return None
    wp = pred.split()
    wg = gt.split()
    # compute edit distance on words using Levenshtein on joined tokens with separator
    # simpler: dynamic programming
    n = len(wg)
    m = len(wp)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):
        dp[i][0] = i
    for j in range(m+1):
        dp[0][j] = j
    for i in range(1,n+1):
        for j in range(1,m+1):
            if wg[i-1] == wp[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    return dp[n][m] / max(1, n)
