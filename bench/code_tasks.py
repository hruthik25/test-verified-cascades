"""
bench/code_tasks.py — harder, execution-verified coding tasks for CortexFlux.

Why: in the V9 runs the cheapest model passed 100% of tasks, so routing could not
show any benefit. These tasks are chosen for edge cases that small models often
miss. Each task has:
  prompt    — precise spec given to the model
  func      — required function/class name
  public    — tests shown in the prompt (a deployed cascade can run these)
  hidden    — tests used only for scoring (never shown to the model)
  reference — a correct solution, used to validate the tests themselves
  forbid    — substrings that must not appear in the solution (e.g. eval)
"""

TASKS = [
    {
        "id": "semver_compare",
        "func": "compare_versions",
        "prompt": "Write compare_versions(a: str, b: str) -> int implementing Semantic Versioning 2.0.0 precedence: return -1 if a<b, 0 if equal, 1 if a>b. Versions look like MAJOR.MINOR.PATCH with optional -prerelease (dot-separated identifiers) and optional +build metadata. Build metadata is ignored. A version with a prerelease has LOWER precedence than the same version without. Prerelease identifiers are compared left to right: numeric identifiers compare numerically, alphanumeric ones lexically in ASCII, numeric identifiers have lower precedence than alphanumeric ones, and a larger set of identifiers wins if all preceding ones are equal.",
        "public": ["assert compare_versions('1.0.0', '2.0.0') == -1", "assert compare_versions('1.0.0-alpha', '1.0.0') == -1"],
        "hidden": ["assert compare_versions('1.0.0+build.1', '1.0.0+build.2') == 0",
                   "assert compare_versions('1.0.0-alpha', '1.0.0-alpha.1') == -1",
                   "assert compare_versions('1.0.0-alpha.1', '1.0.0-alpha.beta') == -1",
                   "assert compare_versions('1.0.0-beta.2', '1.0.0-beta.11') == -1",
                   "assert compare_versions('1.0.0-beta.11', '1.0.0-rc.1') == -1",
                   "assert compare_versions('1.0.0-rc.1', '1.0.0') == -1",
                   "assert compare_versions('1.10.0', '1.9.0') == 1",
                   "assert compare_versions('2.0.0', '2.0.0') == 0"],
        "reference": '''
def compare_versions(a, b):
    def parse(v):
        v = v.split('+', 1)[0]
        core, _, pre = v.partition('-')
        return tuple(int(x) for x in core.split('.')), (pre.split('.') if pre else [])
    def cmp(x, y): return (x > y) - (x < y)
    (ca, pa), (cb, pb) = parse(a), parse(b)
    if ca != cb: return cmp(ca, cb)
    if not pa or not pb: return cmp(not pa, not pb) if (pa or pb) else 0
    for x, y in zip(pa, pb):
        if x == y: continue
        xn, yn = x.isdigit(), y.isdigit()
        if xn and yn: return cmp(int(x), int(y))
        if xn != yn: return -1 if xn else 1
        return cmp(x, y)
    return cmp(len(pa), len(pb))
''',
    },
    {
        "id": "full_justify",
        "func": "full_justify",
        "prompt": "Write full_justify(words: list[str], width: int) -> list[str] that formats words into lines of exactly `width` characters. Pack as many words as possible per line. Distribute extra spaces between words as evenly as possible; if they do not divide evenly, the leftmost gaps get more spaces. The last line, and any line containing a single word, is left-justified and padded with spaces on the right to `width`.",
        "public": ["assert full_justify(['This','is','an','example','of','text','justification.'], 16) == ['This    is    an','example  of text','justification.  ']"],
        "hidden": ["assert full_justify(['What','must','be','acknowledgment','shall','be'], 16) == ['What   must   be','acknowledgment  ','shall be        ']",
                   "assert full_justify(['a'], 1) == ['a']",
                   "assert full_justify(['a','b','c','d','e'], 3) == ['a b','c d','e  ']",
                   "assert full_justify(['Science','is','what','we','understand','well','enough','to','explain','to','a','computer.','Art','is','everything','else','we','do'], 20) == ['Science  is  what we','understand      well','enough to explain to','a  computer.  Art is','everything  else  we','do                  ']"],
        "reference": '''
def full_justify(words, width):
    lines, cur, n = [], [], 0
    for w in words:
        if cur and n + len(cur) + len(w) > width:
            lines.append(cur); cur, n = [], 0
        cur.append(w); n += len(w)
    out = []
    for line in lines:
        if len(line) == 1:
            out.append(line[0].ljust(width)); continue
        gaps, spaces = len(line) - 1, width - sum(map(len, line))
        q, r = divmod(spaces, gaps)
        s = ''
        for i, w in enumerate(line[:-1]):
            s += w + ' ' * (q + (1 if i < r else 0))
        out.append(s + line[-1])
    out.append(' '.join(cur).ljust(width))
    return out
''',
    },
    {
        "id": "safe_eval",
        "func": "evaluate",
        "forbid": ["eval(", "exec(", "compile(", "ast.literal_eval", "__import__"],
        "prompt": "Write evaluate(expr: str) -> float that evaluates an arithmetic expression with + - * / and parentheses, unary minus (e.g. '-3', '2*-(1+1)'), decimal numbers, and arbitrary whitespace. Use normal precedence; * and / bind tighter than + and -, and operators of equal precedence are left-associative. Raise ValueError for malformed input (e.g. '2+', '(1', '1 2'). Do NOT use eval, exec, compile or the ast module.",
        "public": ["assert evaluate('1 + 2 * 3') == 7", "assert evaluate('(1 + 2) * 3') == 9"],
        "hidden": ["assert evaluate('10 - 4 - 3') == 3",
                   "assert evaluate('8 / 4 / 2') == 1",
                   "assert evaluate('2*-(1+1)') == -4",
                   "assert evaluate('-3 + 5') == 2",
                   "assert abs(evaluate('1.5 * 4') - 6.0) < 1e-9",
                   "assert evaluate('  ( ( 2 ) ) ') == 2",
                   "try:\n    evaluate('2+')\n    raise AssertionError('no error')\nexcept ValueError:\n    pass",
                   "try:\n    evaluate('(1')\n    raise AssertionError('no error')\nexcept ValueError:\n    pass",
                   "try:\n    evaluate('1 2')\n    raise AssertionError('no error')\nexcept ValueError:\n    pass"],
        "reference": '''
import re
def evaluate(expr):
    toks = re.findall(r"\\d+\\.?\\d*|\\.\\d+|[-+*/()]|\\S", expr)
    pos = 0
    def peek(): return toks[pos] if pos < len(toks) else None
    def take():
        nonlocal pos
        t = peek()
        if t is None: raise ValueError('unexpected end')
        pos += 1; return t
    def factor():
        t = take()
        if t == '-': return -factor()
        if t == '+': return factor()
        if t == '(':
            v = exprn()
            if take() != ')': raise ValueError('expected )')
            return v
        try: return float(t)
        except ValueError: raise ValueError('bad token ' + t)
    def term():
        v = factor()
        while peek() in ('*', '/'):
            op = take(); r = factor()
            v = v * r if op == '*' else v / r
        return v
    def exprn():
        v = term()
        while peek() in ('+', '-'):
            op = take(); r = term()
            v = v + r if op == '+' else v - r
        return v
    v = exprn()
    if pos != len(toks): raise ValueError('trailing input')
    return v
''',
    },
    {
        "id": "csv_parse",
        "func": "parse_csv_line",
        "forbid": ["import csv", "from csv"],
        "prompt": "Write parse_csv_line(line: str) -> list[str] parsing one RFC 4180 CSV record without using the csv module. Fields are separated by commas. A field may be enclosed in double quotes; inside a quoted field commas are literal and a doubled quote \"\" means one quote character. Unquoted fields are returned as-is (no trimming). An empty line returns [''] and a trailing comma means a final empty field.",
        "public": ["assert parse_csv_line('a,b,c') == ['a','b','c']", "assert parse_csv_line('\"x,y\",z') == ['x,y','z']"],
        "hidden": ["assert parse_csv_line('') == ['']",
                   "assert parse_csv_line('a,') == ['a','']",
                   "assert parse_csv_line(',,') == ['','','']",
                   "assert parse_csv_line('\"he said \"\"hi\"\"\",2') == ['he said \"hi\"','2']",
                   "assert parse_csv_line('\"\"') == ['']",
                   "assert parse_csv_line(' a , b ') == [' a ',' b ']",
                   "assert parse_csv_line('\"a,b\",\"c\"\"d\",e') == ['a,b','c\"d','e']"],
        "reference": '''
def parse_csv_line(line):
    out, cur, i, q = [], [], 0, False
    while i < len(line):
        c = line[i]
        if q:
            if c == '"':
                if i + 1 < len(line) and line[i+1] == '"': cur.append('"'); i += 1
                else: q = False
            else: cur.append(c)
        else:
            if c == ',': out.append(''.join(cur)); cur = []
            elif c == '"' and not cur: q = True
            else: cur.append(c)
        i += 1
    out.append(''.join(cur))
    return out
''',
    },
    {
        "id": "roman_strict",
        "func": "roman_to_int",
        "prompt": "Write roman_to_int(s: str) -> int converting a STRICTLY valid uppercase Roman numeral (1..3999) to an integer. Raise ValueError for any non-canonical or invalid numeral, e.g. 'IIII', 'VV', 'IC', 'IL', 'XM', 'MMMM', '', 'iv'. Only the subtractive pairs IV, IX, XL, XC, CD, CM are allowed.",
        "public": ["assert roman_to_int('MCMXCIV') == 1994", "assert roman_to_int('III') == 3"],
        "hidden": ["assert roman_to_int('MMMCMXCIX') == 3999", "assert roman_to_int('XLII') == 42",
                   "assert roman_to_int('CDXLIV') == 444"] + [
                   f"try:\n    roman_to_int({bad!r})\n    raise AssertionError('accepted {bad}')\nexcept ValueError:\n    pass"
                   for bad in ["IIII", "VV", "IC", "IL", "XM", "MMMM", "", "iv", "VX", "IXI"]],
        "reference": '''
def roman_to_int(s):
    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    def to_roman(n):
        out = ''
        for v, r in vals:
            while n >= v: out += r; n -= v
        return out
    if not isinstance(s, str) or not s or any(c not in 'MDCLXVI' for c in s): raise ValueError(s)
    total, i = 0, 0
    m = {'M':1000,'D':500,'C':100,'L':50,'X':10,'V':5,'I':1}
    for i, c in enumerate(s):
        v = m[c]
        total += -v if i + 1 < len(s) and m[s[i+1]] > v else v
    if not 1 <= total <= 3999 or to_roman(total) != s: raise ValueError(s)
    return total
''',
    },
    {
        "id": "merge_intervals",
        "func": "merge_intervals",
        "prompt": "Write merge_intervals(intervals: list[list[int]]) -> list[list[int]] merging all overlapping OR touching closed intervals ([1,2] and [2,3] merge to [1,3]). Input may be unsorted and may contain intervals given as [end, start] (reversed) which must be normalized first. Return merged intervals sorted by start. Do not mutate the input.",
        "public": ["assert merge_intervals([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]]"],
        "hidden": ["assert merge_intervals([]) == []", "assert merge_intervals([[1,2],[2,3]]) == [[1,3]]",
                   "assert merge_intervals([[5,1],[6,8]]) == [[1,5],[6,8]]",
                   "assert merge_intervals([[1,10],[2,3],[4,5]]) == [[1,10]]",
                   "x=[[3,4],[1,2]]\nmerge_intervals(x)\nassert x==[[3,4],[1,2]]",
                   "assert merge_intervals([[1,1]]) == [[1,1]]"],
        "reference": '''
def merge_intervals(intervals):
    iv = sorted([min(a), max(a)] for a in intervals)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
''',
    },
    {
        "id": "sliding_rate_limiter",
        "func": "RateLimiter",
        "prompt": "Write a class RateLimiter(limit: int, window: float) with method allow(t: float) -> bool implementing a sliding-window log limiter: a request at time t is allowed if fewer than `limit` requests were ALLOWED in the half-open interval (t - window, t]. Denied requests are not recorded. Calls arrive with non-decreasing t.",
        "public": ["r=RateLimiter(2,10)\nassert r.allow(0) and r.allow(1) and not r.allow(2)"],
        "hidden": ["r=RateLimiter(2,10)\nr.allow(0); r.allow(1)\nassert not r.allow(9.99)\nassert r.allow(10)",
                   "r=RateLimiter(1,5)\nassert r.allow(0)\nassert not r.allow(4)\nassert r.allow(5)\nassert not r.allow(9)",
                   "r=RateLimiter(3,1)\nassert all(r.allow(0) for _ in range(3))\nassert not r.allow(0.5)\nassert r.allow(1.0)",
                   "r=RateLimiter(0,5)\nassert not r.allow(0)"],
        "reference": '''
from collections import deque
class RateLimiter:
    def __init__(self, limit, window):
        self.limit, self.window, self.q = limit, window, deque()
    def allow(self, t):
        while self.q and self.q[0] <= t - self.window: self.q.popleft()
        if len(self.q) < self.limit:
            self.q.append(t); return True
        return False
''',
    },
    {
        "id": "json_path",
        "func": "get_path",
        "prompt": "Write get_path(obj, path: str, default=None) that reads nested data using paths like 'a.b[2].c' or '[0].name'. Dots separate dict keys, [n] indexes lists (n may be negative, Python-style). Keys may contain digits ('x.2' means key '2', not index 2). Return `default` if any step is missing, out of range, or of the wrong type. An empty path returns obj itself.",
        "public": ["assert get_path({'a':{'b':[0,1,{'c':5}]}}, 'a.b[2].c') == 5"],
        "hidden": ["assert get_path({'a':[1,2,3]}, 'a[-1]') == 3",
                   "assert get_path({'x':{'2':'two'}}, 'x.2') == 'two'",
                   "assert get_path({'a':{}}, 'a.b.c', default='d') == 'd'",
                   "assert get_path([{'name':'n'}], '[0].name') == 'n'",
                   "assert get_path({'a':[1]}, 'a[5]', 0) == 0",
                   "assert get_path({'a':5}, 'a.b') is None",
                   "assert get_path({'a':1}, '') == {'a':1}",
                   "assert get_path({'a':[[1,2],[3,4]]}, 'a[1][0]') == 3"],
        "reference": '''
import re
def get_path(obj, path, default=None):
    if path == '': return obj
    cur = obj
    for key, idx in re.findall(r"([^.\\[\\]]+)|\\[(-?\\d+)\\]", path):
        try:
            if idx != '':
                if not isinstance(cur, list): return default
                cur = cur[int(idx)]
            else:
                if not isinstance(cur, dict) or key not in cur: return default
                cur = cur[key]
        except (IndexError, KeyError, TypeError):
            return default
    return cur
''',
    },
    {
        "id": "business_days",
        "func": "business_days",
        "prompt": "Write business_days(start: datetime.date, end: datetime.date, holidays: set) -> int counting weekdays (Mon-Fri) in the range [start, end) — start inclusive, end exclusive — that are not in `holidays`. If end <= start return 0. Must be efficient for ranges spanning many years (do not loop day by day over decades).",
        "public": ["import datetime as d\nassert business_days(d.date(2024,1,1), d.date(2024,1,8), set()) == 5"],
        "hidden": ["import datetime as d\nassert business_days(d.date(2024,1,6), d.date(2024,1,8), set()) == 0",
                   "import datetime as d\nassert business_days(d.date(2024,1,8), d.date(2024,1,8), set()) == 0",
                   "import datetime as d\nassert business_days(d.date(2024,1,10), d.date(2024,1,1), set()) == 0",
                   "import datetime as d\nassert business_days(d.date(2024,1,1), d.date(2024,1,8), {d.date(2024,1,1), d.date(2024,1,6)}) == 4",
                   "import datetime as d, time\nt=time.time(); n=business_days(d.date(1900,1,1), d.date(2900,1,1), set())\nassert n == 260889\nassert time.time()-t < 1.0"],
        "reference": '''
import datetime
def business_days(start, end, holidays):
    if end <= start: return 0
    days = (end - start).days
    weeks, rem = divmod(days, 7)
    count = weeks * 5
    wd = start.weekday()
    for i in range(rem):
        if (wd + i) % 7 < 5: count += 1
    count -= sum(1 for h in holidays if start <= h < end and h.weekday() < 5)
    return count
''',
    },
    {
        "id": "top_k_words",
        "func": "top_k_words",
        "prompt": "Write top_k_words(text: str, k: int) -> list[str] returning the k most frequent words. Words are maximal runs of letters a-z (case-insensitive; apostrophes split words; digits are not letters). Ties are broken alphabetically. If fewer than k distinct words exist, return all of them. k <= 0 returns [].",
        "public": ["assert top_k_words('b a b c a b', 2) == ['b','a']"],
        "hidden": ["assert top_k_words('The the THE cat', 1) == ['the']",
                   "assert top_k_words('x y z', 5) == ['x','y','z']",
                   "assert top_k_words('dog cat', 0) == []",
                   "assert top_k_words(\"don't stop\", 3) == ['don','stop','t']",
                   "assert top_k_words('a1b a2b', 2) == ['a','b']",
                   "assert top_k_words('', 3) == []"],
        "reference": '''
import re
from collections import Counter
def top_k_words(text, k):
    if k <= 0: return []
    c = Counter(re.findall(r"[a-z]+", text.lower()))
    return [w for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:k]]
''',
    },
    {
        "id": "min_window",
        "func": "min_window",
        "prompt": "Write min_window(s: str, t: str) -> str returning the shortest substring of s containing every character of t including duplicates (multiset). If several shortest windows exist, return the leftmost. Return '' if none exists or t is empty. Must run in O(len(s) + len(t)).",
        "public": ["assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'"],
        "hidden": ["assert min_window('a', 'aa') == ''", "assert min_window('aa', 'aa') == 'aa'",
                   "assert min_window('abc', '') == ''", "assert min_window('ab', 'b') == 'b'",
                   "assert min_window('aaflslflsldkalskaaa', 'aaa') == 'aaa'",
                   "assert min_window('cabwefgewcwaefgcf', 'cae') == 'cwae'",
                   "import time\ns='a'*200000+'b'\nt0=time.time()\nassert min_window(s,'ab')=='ab'\nassert time.time()-t0 < 2"],
        "reference": '''
from collections import Counter
def min_window(s, t):
    if not t: return ''
    need, missing = Counter(t), len(t)
    best, left = (0, 0), 0
    for right, c in enumerate(s, 1):
        if need[c] > 0: missing -= 1
        need[c] -= 1
        if missing == 0:
            while need[s[left]] < 0:
                need[s[left]] += 1; left += 1
            if not best[1] or right - left < best[1] - best[0]: best = (left, right)
            need[s[left]] += 1; missing += 1; left += 1
    return s[best[0]:best[1]]
''',
    },
    {
        "id": "dijkstra_paths",
        "func": "shortest_paths",
        "prompt": "Write shortest_paths(n: int, edges: list[tuple[int,int,float]], src: int) -> list[float] returning shortest distances from src to every node 0..n-1 in a DIRECTED graph with non-negative weights. Unreachable nodes get float('inf'). Parallel edges and self-loops may appear. Must handle n=100000 with 300000 edges in under 2 seconds.",
        "public": ["assert shortest_paths(3, [(0,1,1),(1,2,2),(0,2,5)], 0) == [0,1,3]"],
        "hidden": ["import math\nassert shortest_paths(3, [(0,1,1)], 0)[2] == math.inf",
                   "assert shortest_paths(2, [(0,1,5),(0,1,2),(1,1,0)], 0) == [0,2]",
                   "assert shortest_paths(3, [(1,0,1)], 0) == [0, float('inf'), float('inf')]",
                   "assert shortest_paths(1, [], 0) == [0]",
                   "import random, time\nrandom.seed(0); n=100000\ne=[(random.randrange(n),random.randrange(n),random.random()) for _ in range(300000)]\nt=time.time(); d=shortest_paths(n,e,0)\nassert time.time()-t < 2.0 and d[0]==0"],
        "reference": '''
import heapq
def shortest_paths(n, edges, src):
    adj = [[] for _ in range(n)]
    for u, v, w in edges: adj[u].append((v, w))
    dist = [float('inf')] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd; heapq.heappush(pq, (nd, v))
    return dist
''',
    },
]
