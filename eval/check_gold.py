"""评测集标注自检。

评测集的可信度取决于一件事：每题的 gold 标注在语料里**确实存在**。
标注写错（文件名不存在、关键词是自己概括的、数值记错）不会报错，
只会让 Recall 莫名偏低，然后被误读成"检索策略不行"。

所以这个脚本只做静态校验，不跑检索、不调 LLM：
把每条标注拿回原文去比对，把对不上的条目点出来。

### 校验项

1. `id` 唯一
2. `source_docs` 里的每个文件名在语料目录下真实存在
3. `answer_keywords` 里的每个词在对应文档原文中真实出现
4. `type` 属于给定的封闭集合
5. 构成符合 `--expect` 声明的条数（可关闭）
6. 无解题不得带 ground_truth 与 answer_keywords（拒答判定不依赖它们）

第 3 项最容易出问题：关键词必须是原文里抄下来的词，
不能是自己概括的说法——概括出来的词在原文里根本不存在，
判定自然永远落空。

### 用法

```bash
# 默认：政策语料（80 条，type 走 waybill/region/amount/policy）
uv run python eval/check_gold.py

# 技术笔记语料（25 条，type 只有 tech，没有跨文档题）
uv run python eval/check_gold.py \
    --questions data/eval/questions-tech.jsonl \
    --docs data/corpus-tech \
    --types tech \
    --expect single=20,cross=0,unanswerable=5
```

两份语料的字段口径本来就不同（政策题分 waybill / region / amount / policy，
技术题只有 tech），所以 `--types` 与 `--expect` 必须能换，不能写死；
换语料时忘记这两项，脚本会用政策语料的口径去判技术语料，
结果是 25 条全报"type 非法"——那种报错比不检查更坏，因为它会让人不再信这个脚本。

`--expect none` 表示跳过第 5 项的条数断言。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = ROOT / "data" / "eval" / "questions.jsonl"
DEFAULT_DOCS = ROOT / "data" / "docs"
DEFAULT_TYPES = "waybill,region,amount,policy"
DEFAULT_EXPECT = "single=60,cross=10,unanswerable=10"

REQUIRED_FIELDS = {"id", "question", "source_docs", "answer_keywords", "type", "answerable"}


def parse_types(raw: str) -> set[str]:
    types = {item.strip() for item in raw.split(",") if item.strip()}
    if not types:
        raise SystemExit("[致命] --types 为空")
    return types


def parse_expect(raw: str) -> dict[str, int] | None:
    if raw.strip().lower() in {"none", "off", "skip"}:
        return None

    expect: dict[str, int] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep or not value.strip().isdigit():
            raise SystemExit(
                "[致命] --expect 格式应为 single=60,cross=10,unanswerable=10，"
                f"收到：{raw!r}"
            )
        expect[key.strip()] = int(value)
    if not expect:
        raise SystemExit("[致命] --expect 未解析出任何条数")
    return expect


def resolve(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_questions(path: Path) -> list[tuple[int, dict]]:
    rows: list[tuple[int, dict]] = []
    for lineno, line in enumerate(path.open(encoding="utf-8"), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append((lineno, json.loads(line)))
        except json.JSONDecodeError as exc:
            print(f"[致命] 第 {lineno} 行不是合法 JSON：{exc}")
            sys.exit(1)
    return rows


def classify(row: dict) -> str:
    if not row.get("answerable", True):
        return "unanswerable"
    return "cross" if len(row.get("source_docs") or []) >= 2 else "single"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测集标注自检（静态，不跑检索）")
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS),
        help=f"评测集 jsonl，默认 {DEFAULT_QUESTIONS.relative_to(ROOT)}",
    )
    parser.add_argument(
        "--docs",
        default=str(DEFAULT_DOCS),
        help=f"语料目录，默认 {DEFAULT_DOCS.relative_to(ROOT)}",
    )
    parser.add_argument(
        "--types",
        default=DEFAULT_TYPES,
        help=f"合法 type 的封闭集合，逗号分隔，默认 {DEFAULT_TYPES}",
    )
    parser.add_argument(
        "--expect",
        default=DEFAULT_EXPECT,
        help=f"期望构成，如 single=60,cross=10,unanswerable=10；默认 {DEFAULT_EXPECT}，none 表示不校验",
    )
    args = parser.parse_args(argv)

    questions = resolve(args.questions)
    docs_dir = resolve(args.docs)
    valid_types = parse_types(args.types)
    expect = parse_expect(args.expect)

    if not questions.exists():
        print(f"[致命] 找不到评测集：{questions}")
        return 1
    if not docs_dir.is_dir():
        print(f"[致命] 找不到语料目录：{docs_dir}")
        return 1

    rows = load_questions(questions)
    problems: list[str] = []

    print(f"评测集：{questions}")
    print(f"语料目录：{docs_dir}")

    # 1. id 唯一
    ids = Counter(row["id"] for _lineno, row in rows if "id" in row)
    for key, count in ids.items():
        if count > 1:
            problems.append(f"id 重复：{key} 出现 {count} 次")

    # 2/3/4. 逐条校验
    kind_count: Counter[str] = Counter()
    cache: dict[str, str] = {}
    kw_total = 0
    kw_miss = 0

    for lineno, row in rows:
        kind = classify(row)
        kind_count[kind] += 1

        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            problems.append(f"第 {lineno} 行缺字段：{sorted(missing)}")
            continue

        if row["type"] not in valid_types:
            problems.append(
                f"第 {lineno} 行 type 非法：{row['type']!r}"
                f"（合法值 {sorted(valid_types)}，如需新增请用 --types）"
            )

        # 无解题按定义就没有来源文档，第 2、3 项对它不适用
        if kind == "unanswerable":
            continue

        sources = row["source_docs"] or []
        if not sources:
            problems.append(f"第 {lineno} 行 source_docs 为空")
            continue

        texts: list[str] = []
        for name in sources:
            if name not in cache:
                path = docs_dir / name
                cache[name] = path.read_text(encoding="utf-8") if path.exists() else ""
                if not path.exists():
                    problems.append(f"第 {lineno} 行 source 文件不存在：{name}")
            if cache[name]:
                texts.append(cache[name])

        if not texts:
            continue

        for kw in row["answer_keywords"]:
            kw_total += 1
            if not any(kw in t for t in texts):
                kw_miss += 1
                problems.append(
                    f"第 {lineno} 行关键词未在原文命中：{kw!r}"
                    f"（source_docs={sources}）"
                )

    # 5. 构成
    if expect is None:
        composition_note = "（--expect none，不做条数断言）"
    else:
        composition_note = ""
        for kind, want in expect.items():
            got = kind_count.get(kind, 0)
            if got != want:
                problems.append(f"{kind} 期望 {want} 条，实际 {got} 条")

    # 6. 无解题不该带 gold
    for lineno, row in rows:
        if classify(row) == "unanswerable":
            if row.get("ground_truth") or row.get("answer_keywords"):
                problems.append(f"第 {lineno} 行无解题带了 gold 标注")

    total = len(rows)
    print(f"总计：{total} 条")
    print(
        f"构成：单文档 {kind_count.get('single', 0)} / "
        f"跨文档 {kind_count.get('cross', 0)} / "
        f"无解 {kind_count.get('unanswerable', 0)}{composition_note}"
    )
    print(f"关键词：{kw_total} 个，未命中 {kw_miss} 个")

    if not problems:
        print("标注自检通过：文件名与关键词全部命中原文")
        return 0

    print(f"\n发现 {len(problems)} 个问题：")
    for item in problems:
        print(f"  - {item}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
