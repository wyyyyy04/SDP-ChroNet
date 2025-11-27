def reverse_complement(seq: str) -> str:
    """
    返回 DNA 序列的反向互补序列（支持 IUPAC 含糊碱基）。
    输入会先转为大写。
    """
    seq = seq.upper()
    complement_table = str.maketrans(
        "ACGTRYMKBDHVNURYSWKMBDHVN",  # 包含 U 以及重复以兼容一些变体写法
        "TGCAYRKMVHDBNA RYSWKMVHDBN".replace(" ", "")  # 对应互补（U->A）
    )
    return seq.translate(complement_table)[::-1]


def load_Bi(cell_line):
    x_region = '/root/data/' + cell_line + '/' + 'x.fasta'
    y_region = '/root/data/' + cell_line + '/' + 'y.fasta'
    x_forward = []
    x_reverse = []  # 现在将存放“反向互补”而非仅反向
    y_forward = []
    y_reverse = []  # 同上

    # 读 x.fasta
    with open(x_region, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('>'):
                continue
            s = line.upper()
            x_forward.append(s)
            x_reverse.append(reverse_complement(s))

    # 读 y.fasta
    with open(y_region, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('>'):
                continue
            s = line.upper()
            y_forward.append(s)
            y_reverse.append(reverse_complement(s))

    return x_forward, x_reverse, y_forward, y_reverse