import json
import math
import re
from collections import defaultdict, deque
from rlvr.prompting import prompt_hash

def _integer(value, minimum=0):
    return type(value) is int and value >= minimum

def _passrates(rows):
    if not isinstance(rows, list):
        raise ValueError('passrates must be a list')
    seen = {}
    for row in rows:
        if (not isinstance(row, dict)
                or not isinstance(row.get('id'), str) or not row['id']
                or not isinstance(row.get('family'), str) or not row['family']
                or not _integer(row.get('c')) or row['c'] > 8
                or not _integer(row.get('n', 8)) or row.get('n', 8) != 8
                or row['id'] in seen):
            raise ValueError('Invalid or duplicate passrate row')
        seen[row['id']] = row
    return seen


"""Split tasks and calibrate offline group sampling."""


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError('expr must be str')
    matches = [m for m in re.finditer(r'[0-9]+|[()+*\-]|\s+|.', expr) if not m[0].isspace()]
    tokens = [m[0] for m in matches]
    pos = 0
    def atom():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError('Missing operand')
        t = tokens[pos]
        pos += 1
        if t == '(':
            result = expression()
            if pos >= len(tokens) or tokens[pos] != ')':
                raise ValueError('Missing closing parenthesis')
            pos += 1
            return result
        if t == '-':
            if pos >= len(tokens) or not re.fullmatch(r'[0-9]+', tokens[pos]) or matches[pos - 1].end() != matches[pos].start():
                raise ValueError('Minus must precede a literal')
            value = '-' + tokens[pos]
            pos += 1
            return str(int(value))
        if re.fullmatch(r'[0-9]+', t):
            return str(int(t))
        raise ValueError('Invalid operand')
    def combine(left, op, right):
        if op in ('+', '*'):
            left, right = sorted((left, right))
        return '(' + left + op + right + ')'
    def product():
        nonlocal pos
        left = atom()
        while pos < len(tokens) and tokens[pos] == '*':
            pos += 1
            left = combine(left, '*', atom())
        return left
    def expression():
        nonlocal pos
        left = product()
        while pos < len(tokens) and tokens[pos] in ('+', '-'):
            op = tokens[pos]
            pos += 1
            left = combine(left, op, product())
        return left
    result = expression()
    if pos != len(tokens):
        raise ValueError('Unexpected token')
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError('rows must be a list')
    prepared = []
    priority = {'heldout': 0, 'dev': 1, 'train_pool': 2}
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k] for k in ('id', 'family', 'expr')):
            raise ValueError('Invalid row')
        if row.get('split') not in priority:
            raise ValueError('Invalid split')
        split = 'heldout' if row['family'] in heldout_families else row['split']
        if split == 'heldout' and row['family'] not in heldout_families:
            raise ValueError('Non-heldout family in heldout')
        prompt = row.get('prompt')
        if not isinstance(prompt, list) or not prompt or any(not isinstance(m, dict) or not isinstance(m.get('role'), str) or not isinstance(m.get('content'), str) for m in prompt):
            raise ValueError('Invalid prompt')
        fingerprint = expr_fingerprint(row['expr'])
        prepared.append((row, split, fingerprint, prompt_hash(prompt)))
    prepared.sort(key=lambda v: (v[0]['id'], priority[v[1]], json.dumps(v[0], ensure_ascii=False, sort_keys=True)))
    result = {k: [] for k in ('train_pool', 'dev', 'heldout')}
    ids, prompts, expressions = set(), set(), set()
    for row, split, fingerprint, digest in prepared:
        if row['id'] in ids or digest in prompts or fingerprint in expressions:
            continue
        ids.add(row['id'])
        prompts.add(digest)
        expressions.add(fingerprint)
        result[split].append(row.copy())
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1 or not _integer(G, 1):
        raise ValueError('Invalid probability or group size')
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _integer(n) or not _integer(lo) or not _integer(hi) or not lo <= hi <= 8 or type(per_family) is not bool:
        raise ValueError('Invalid selection parameters')
    validated = _passrates(passrates)
    eligible = sorted((r for r in validated.values() if lo <= r['c'] <= hi), key=lambda r: (abs(r['c'] - 4), r['id']))
    if len(eligible) < n:
        raise ValueError('Not enough eligible rows')
    if not per_family:
        return [r['id'] for r in eligible[:n]]
    groups = defaultdict(deque)
    for row in eligible:
        groups[row['family']].append(row['id'])
    result = []
    while len(result) < n:
        for family in sorted(groups):
            if groups[family]:
                result.append(groups[family].popleft())
                if len(result) == n:
                    break
    return result


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    lookup = _passrates(passrates)
    zero_std_prob(0.5, G)
    if not isinstance(ids, list) or any(not isinstance(i, str) or i not in lookup for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Invalid requested IDs')
    return sum(zero_std_prob(lookup[i]['c'] / 8, G) for i in ids) / len(ids) if ids else 0.0
