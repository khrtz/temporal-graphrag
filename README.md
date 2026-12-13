# temporal-graphrag

ノートや本のハイライトから、**いつから・いつまで成り立っていたか**を持つ知識グラフを作り、それを使って質問に答える Python ライブラリ（GraphRAG）。

日本語 ・ [English](README.en.md)

![license AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-257de0?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-257de0?style=flat-square)
![storage DuckDB](https://img.shields.io/badge/storage-DuckDB-666666?style=flat-square)
![LLM Ollama](https://img.shields.io/badge/LLM-Ollama%20(default)-666666?style=flat-square)

![examples/ のノートから作ったグラフを 2 つの日付で切り出した図。2024-03-01 には Team Atlas が daily standups と remote work を adopted しているが、2025-06-01 には dropped と ended に置き換わっている](docs/images/hero.png)

<sub>上の図は、同梱の架空のノート 8 本とハイライト 2 件を GLiNER と qwen2.5:7b で取り込んだ実際の結果のうち 2 つの部分を、2 つの日付で切り出したものです（`scripts/run_example.py` → `scripts/make_figures.py`）。青は、2 つの日付の間で述語が変わった組です。</sub>

---

Obsidian の Markdown や Kindle の `My Clippings.txt` を読み、文中の固有表現（GLiNER）と、それらの関係（LLM による JSON 抽出）を取り出して DuckDB に保存します。関係にはノートの日付から `valid_from` が付き、同じ主語と目的語について後から違う述語が出てくると、古い関係に `valid_until` が入ります。消すのではなく閉じるので、「2024 年 1 月の時点では何が成り立っていたか」を後から引けます。

質問は 5 種類（simple / relational / temporal / exploratory / contradiction）に分け、それぞれ別の方法で文脈を集めてから LLM に答えさせます。

## 何が解けるのか

| 手段 | できないこと | このライブラリ |
| --- | --- | --- |
| ベクトル検索だけの RAG | 「A と B の共通点」のように、別々のノートにある事実をつなぐ質問。古いノートと新しいノートのどちらが今の考えかを区別すること | 関係をグラフにして経路で答える。関係ごとに有効期間を持つ |
| 有効期間を持たない GraphRAG | 「チームは以前はリモートだったが今は出社している」を、矛盾した 2 本の辺として並べてしまう | 後の記述が前の記述を閉じる。時点を指定した切り出し（`relations_at`）と、関係の年表（`timeline`）が引ける |
| サーバー型の時間付き知識グラフ（グラフ DB を別に立てるもの） | 個人のノートに使うには準備が重い | DuckDB のファイル 1 つ。ベクトルも同じファイルに入る。LLM と埋め込みは手元の Ollama |

## インストール

PyPI には公開していません。GitHub から入れます。

```bash
pip install "temporal-graphrag[gliner] @ git+https://github.com/khrtz/temporal-graphrag"
```

| extra | 中身 | 要るとき |
| --- | --- | --- |
| （なし） | duckdb, pydantic, httpx, python-frontmatter, python-dateutil | グラフの保存と照会、Ollama の LLM と埋め込み |
| `[gliner]` | gliner（torch を含む） | ノートからの固有表現の抽出 |
| `[st]` | sentence-transformers | Ollama を使わずに手元で埋め込む |
| `[chroma]` | chromadb | ベクトルを DuckDB ではなく Chroma に置く |
| `[figures]` | matplotlib, networkx | 図の再生成 |

Ollama を使う場合は、先にモデルを取得します。

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

## 最小の使用例（モデル不要）

グラフの部分はモデルなしで動きます（[examples/minimal.py](examples/minimal.py)）。

```python
from datetime import datetime
from temporal_graphrag import GraphBuilder, GraphStore

store = GraphStore("graph.duckdb")  # GraphStore() ならメモリ上
builder = GraphBuilder(store)       # 埋め込みなし: 名前の完全一致だけで統合

atlas = builder.resolve_entity("Team Atlas", "organization")
remote = builder.resolve_entity("remote work")
builder.add_relation(atlas, "adopted", remote, valid_from=datetime(2023, 6, 19))
builder.add_relation(atlas, "ended", remote, valid_from=datetime(2025, 3, 10))  # 前の関係を閉じる

drucker = builder.resolve_entity("Drucker", "person")
adler = builder.resolve_entity("Adler", "person")
contribution = builder.resolve_entity("contribution")
builder.add_relation(drucker, "emphasized", contribution, valid_from=datetime(2024, 1, 22))
builder.add_relation(adler, "emphasized", contribution, valid_from=datetime(2024, 1, 22))

store.relations_at(datetime(2024, 1, 1))          # その時点で成り立つ関係
store.find_paths(drucker, adler, max_hops=2)      # Drucker -> contribution -> Adler
store.find_contradictions()                       # kind="change"（adopted は 2025-03-10 で閉じた）
```

実行すると次のように出ます。

```
2024-01-01 ['Team Atlas adopted remote work']
2025-06-01 ['Adler emphasized contribution', 'Drucker emphasized contribution', 'Team Atlas ended remote work']
Drucker -> contribution -> Adler
change adopted 2025-03-10 00:00:00 | ended
```

## ノートから作って質問する

```python
from temporal_graphrag import GlinerRecognizer, OllamaEmbedder, OllamaLLM, TemporalGraphRAG

rag = TemporalGraphRAG(
    "graph.duckdb",
    embedder=OllamaEmbedder("nomic-embed-text"),
    llm=OllamaLLM("qwen2.5:7b"),
    ner=GlinerRecognizer("urchade/gliner_medium-v2.1"),
)
rag.ingest_obsidian("path/to/vault")              # frontmatter の date を valid_from に使う
rag.ingest_kindle("path/to/My Clippings.txt")     # Added on の日付を使う

answer = rag.ask("How has Team Atlas changed over time?")
print(answer.query_type, answer.reasoning_path, answer.sources)
print(answer.answer)

ctx = rag.retrieve("Are there contradictions in my notes?")  # LLM に答えさせず、集めた文脈だけ見る
print(ctx.to_context())
```

コマンドでも同じことができます（Ollama と GLiNER を使います）。

```bash
temporal-graphrag --db graph.duckdb ingest --vault examples/notes --kindle "examples/kindle/My Clippings.txt"
temporal-graphrag --db graph.duckdb ask "How has Team Atlas changed over time?"
temporal-graphrag --db graph.duckdb context "Are there contradictions in my notes?"   # LLM の回答なし
```

### 出力例

同梱の `examples/` を `scripts/run_example.py` で 1 回通したときの実際の出力です（qwen2.5:7b、nomic-embed-text、urchade/gliner_medium-v2.1。全文は [docs/data/example_run.json](docs/data/example_run.json)）。回答の文章は LLM が書いたもので、毎回少しずつ変わります。

```
$ temporal-graphrag --db graph.duckdb ask "How has Team Atlas changed over time?"
type: temporal
path:
  [2023-04-03 .. now] Team Atlas --are--> half of us
  [2023-04-03 .. 2024-06-05] Team Atlas --adopted--> daily standups
  [2023-04-03 .. now] daily standups --keep--> Team Atlas
  [2023-06-19 .. 2025-03-10] Team Atlas --adopted--> remote work
  [2024-06-05 .. now] Team Atlas --dropped--> daily standups
  [2025-03-10 .. now] Team Atlas --ended--> remote work
sources: 2024-06-05-atlas-written-updates.md, 2025-03-10-atlas-office-days.md, 2023-06-19-atlas-remote.md, 2023-04-03-atlas-standups.md, My Clippings.txt

Team Atlas initially adopted daily standups in April 2023 to keep the team in sync while half of the members were fully remote (2023-04-03-atlas-standups.md). However, by June 2024, daily standups were dropped as they had turned into status reports for the manager, and the team switched to written updates posted once a day, with meetings reserved only for decisions (2024-06-05-atlas-written-updates.md). In March 2025, the team ended fully remote work and began meeting in the office two days a week, as some new members found virtual mentoring challenging (2025-03-10-atlas-office-days.md). Initially, the team went fully remote in June 2023 due to the lease ending in August of the same year, and people reported fewer interruptions and more focused time (2023-06-19-atlas-remote.md).

The timeline shows a shift from daily standups to written updates, and from fully remote work to a hybrid model with in-office meetings.
```

`path` の 1 行目と 3 行目（「Team Atlas --are--> half of us」など）は抽出の誤りです。年表はそれも含めてそのまま LLM に渡しています。

矛盾の質問では、同じ組で述語が変わった 3 組が見つかり、どれも区間が重ならない `change` でした。

```
$ temporal-graphrag --db graph.duckdb ask "Are there contradictions in my notes?"
type: contradiction
path:
  change: Team Atlas --adopted--> daily standups | Team Atlas --dropped--> daily standups
  change: Team Atlas --adopted--> remote work | Team Atlas --ended--> remote work
  change: Adler --saw as the basis of a meaningful life--> Social interest | Adler --applied--> Social interest
```

3 組目は言い換えを変化と見なした誤りです（下の「制限」）。回答の LLM は 3 組とも「矛盾ではなく変化」と答えました。

「What do Drucker and Adler have in common?」は relational に分類されましたが、この実行のグラフでは Peter Drucker と Adler が 2 ホップ以内でつながっておらず、経路は見つかりませんでした。回答はベクトル検索で取ったノートの本文から作られています。

## API の要点

| 名前 | 役割 |
| --- | --- |
| `TemporalGraphRAG(db, embedder=, llm=, ner=, config=)` | 取り込みと質問の入口。`ingest_obsidian` / `ingest_kindle` / `ingest_documents` / `ingest_text` / `retrieve` / `ask` |
| `GraphStore(db)` | DuckDB の保存先。`add_relation`, `invalidate_relation`, `relations_at(t)`, `get_relations_for_entity(id, at=t)`, `timeline(id)`, `find_paths(a, b, max_hops, at=t)`, `traverse`, `find_contradictions`, `degree`, `components` |
| `GraphBuilder(store, vectors=, embedder=, config=)` | 抽出結果を実体と関係に変える。名前の統合と、後の記述で前の記述を閉じる処理 |
| `Embedder`（Protocol） | `embed_documents(texts)` と `embed_query(text)`。実装は `OllamaEmbedder`（`/api/embed`、無ければ `/api/embeddings`）と `SentenceTransformerEmbedder`（Hugging Face の ID） |
| `LLM`（Protocol） | `generate(prompt, system=)` と `generate_json(prompt, schema)`。実装は `OllamaLLM`（構造化出力）と `OpenAICompatibleLLM`（`/v1/chat/completions`） |
| `EntityRecognizer`（Protocol） | `extract(text) -> list[NamedEntity]`。実装は `GlinerRecognizer` |
| `VectorStore`（Protocol） | `DuckDBVectorStore`（既定、同じファイル）と `ChromaVectorStore` |
| `classify(question, llm=None)` | 質問の種類。キーワード（英語と日本語）で決まらないときだけ LLM に聞く |
| `GraphRAGConfig` | 閾値などの既定値（[docs/tuning.md](docs/tuning.md)） |

LLM・埋め込み・固有表現の 3 つは Protocol なので、同じメソッドを持つオブジェクトなら何でも渡せます。テストはこの仕組みで、偽の LLM・埋め込み・固有表現を使ってモデルなしで回しています。

## 仕組み

![取り込み: ノート → チャンク分割 → GLiNER → LLM の JSON 抽出 → 名前の統合 → DuckDB。ノートの日付が valid_from になる。質問: 分類 → 種類ごとの取得 → LLM の回答](docs/images/pipeline.png)

1. **日付** — Obsidian は frontmatter の `date` / `created`、Kindle は `Added on`、無ければファイルの更新時刻。本文中の日付は最後に使います（「1954 年に出版」のような、ノートを書いた日ではない日付が多いため）。
2. **チャンク分割** — 見出し → 段落 → 行 → 文の順で区切り、512 トークン（文字数 ÷ 4 で見積もり）以内にまとめます。Kindle のハイライトは 1 件 1 チャンク。
3. **固有表現** — GLiNER（スコア 0.35 以上）。代名詞（everyone, people, thee など）は捨てます。
4. **関係** — LLM に固有表現の一覧と本文を渡し、`{subject, predicate, object, confidence}` の JSON を返させます（Ollama の構造化出力、pydantic で検証）。自己申告の confidence が 0.5 未満は捨てます。固有表現の一覧に無い端点でも、本文にそのまま出てくる 4 語以下の語なら実体として残します。
5. **名前の統合** — 完全一致（大小文字と別名を含む）→ 部分一致の候補を埋め込みのコサイン類似度 0.85 以上で統合 → 新しい実体。
6. **時間** — 同じ主語と目的語に別の述語が後から来たら、前の関係の `valid_until` を新しい関係の `valid_from` にします。古いノートを後から取り込んだ場合も、同じ区間になるようにしています。同じ述語の繰り返しは追加しません。

### 質問の 5 種類

![質問の種類ごとの例と、文脈の集め方](docs/images/query_types.png)

### 時間付きの辺

![Team Atlas の関係を時間軸に並べた図。adopted daily standups は 2023-04-03 から 2024-06-05 まで、adopted remote work は 2023-06-19 から 2025-03-10 まで。破線の日付で成り立つ関係だけが青い](docs/images/temporal_edges.png)

区間は `[valid_from, valid_until)` の半開区間です。閉じた日付ちょうどには新しい関係だけが成り立ちます。

## 数値

**精度の評価はしていません。** 抽出の正しさや回答の質を測った自前の数値はありません。他の論文やライブラリの数値もここには載せません。

載せられる実測は、同梱の例を 1 回通したときの規模と時間だけです。

| 項目 | 値 |
| --- | --- |
| 入力 | ノート 8 本、ハイライト 2 件（チャンク 10） |
| 実体 | 36 |
| 関係 | 25（開いている 22、後のノートで閉じた 3） |
| 端点を解決できず捨てた関係 | 15 |
| 述語が変わった組（矛盾の検出） | 3（すべて change、うち 1 組は言い換え） |
| 取り込みの時間 | 186.9 秒（GLiNER の読み込みを含む） |
| 質問 1 件の時間 | 1.2〜4.3 秒（5 問） |

条件: Windows 11、Python 3.12.10、Ollama 0.40.21（qwen2.5:7b Q4_K_M と nomic-embed-text を RTX 3080 10GB で実行）、GLiNER は torch の CPU 版。GPU は他の処理と共有していたので、時間は目安です。コードを直しながら 4 回通したうち、この版のコードで完走した回の値です（その後の 4 回目は、GPU の取り合いで関係の抽出の呼び出しが時間切れになったので止めました）。

件数のグラフは付けていません。1 回の実行で数が 1 組あるだけなので、表で足ります。

## 設計の判断と、試して捨てたもの

- **後の記述で前の記述を閉じる（`supersede="same_pair"`）を既定にした。** 元の実装は `valid_until` を付ける処理がなく、すべての関係が開いたままでした。それでは時点の切り出しが意味を持たないので、同じ主語と目的語で述語が変わったら前を閉じるようにしました。`supersede="none"` で元の動きに戻せます。
- **ノートの日付を本文中の日付より先に使う。** 元は本文の日付が先で、さらに本文全体をあいまいに日付として解釈していたため、「3 chapters」のような数字から日付を作ることがありました。本文全体の解釈はやめました。
- **ベクトルを DuckDB に置くのを既定にした。** Chroma を必須にすると依存が重くなります。個人のノートの量なら全件のコサイン計算で足りるので、グラフと同じファイルに入れました。Chroma は `[chroma]` で選べます。
- **Instructor をやめて Ollama の構造化出力にした。** JSON スキーマを Ollama の `format` に渡し、pydantic で検証し、壊れていたら 1 回やり直します。依存が httpx だけになりました。
- **同期 API にした。** 元は API サーバー向けに一部が async でしたが、ライブラリとしては同期のほうが組み込みやすいので揃えました。
- **FastAPI のサーバーと Tauri のデスクトップ画面は外した。** ライブラリの範囲を小さくするためです。
- **GLiNER のラベルに `practice` を足した。** 例のノートで「remote work」が `concept` では 0.32（閾値未満）、`practice` では 0.37 でした。
- **LLM が返した端点のうち、本文にそのまま出てくるものは実体として残すようにした。** この変更の前の最初の実行では、LLM が返した関係のうち 17 件が「端点が固有表現の一覧に無い」という理由で捨てられ、残ったのは 13 件でした。最初は長さの上限なしで残したところ、「Drucker argues that knowledge workers should ...」のような文がまるごと実体になったので、4 語以下に絞りました。
- **代名詞を捨てるようにした。** GLiNER が everyone, People, we, thee, thou を person として拾っていました。

## 制限・既知の課題

- **言い換えを「変化」と見なす。** 同じ主語と目的語で述語の表現が違うだけでも、前の関係を閉じます。例の実行では「Adler --saw as the basis of a meaningful life--> Social interest」が、次のノートの「Adler --applied--> Social interest」で閉じられました。述語の正規化や意味の比較はしていません。
- **矛盾の検出は手がかりにすぎない。** 同じ主語と目的語で述語が違う組を出すだけで、本当に矛盾しているかは判断しません（その判断は回答の LLM に任せています）。向きが逆の組（B → A）は比べません。
- **LLM の confidence は較正されていない。** 例の実行ではほぼすべて 1.0 でした。閾値 0.5 はあまり効いていません。
- **抽出の質は LLM 次第。** 例でも「Team Atlas --are--> half of us」のような関係が入りました。
- **閾値は調整していない。** 0.35 / 0.5 / 0.85 などは元の実装の値のままです（[docs/tuning.md](docs/tuning.md)）。
- **`urchade/gliner_medium-v2.1` は英語向け。** 日本語のノートには `urchade/gliner_multi-v2.1` を指定してください。質問の分類のキーワードは日本語も持っています。
- **トークン数は文字数 ÷ 4 の見積もり。** 日本語ではチャンクが指定より大きくなります。
- **ベクトル検索は全件走査。** 数万チャンクを超えるなら `ChromaVectorStore` を使ってください。
- **ノートを書き換えると、別の文書として追加される。** 内容のハッシュで重複を見ているので、古い版から取り出した関係は残ります。

## 元の実装から直した不具合

- サーバーが Ollama のモデル名 `nomic-embed-text` を sentence-transformers に渡していた（Hugging Face の ID ではないので読み込めない）。→ 埋め込みを Protocol にし、`SentenceTransformerEmbedder` は Ollama の名前を受け取ると説明付きで止まるようにした。
- 取り込みのコマンドが、存在しない `OllamaEmbedder` などを import していて動かなかった。→ `OllamaEmbedder` を実装し、コマンドを作り直した。
- 名前を別名として統合するとき、同じ ID で INSERT し直して主キー違反になっていた。→ `update_entity` を追加。
- frontmatter の `date: 2024-01-22`（YAML の日付型）が JSON にできず、文書の記録で落ちていた。
- LLM に渡す文脈に、実体の名前ではなく内部 ID（32 桁の16進数）が入っていた。
- 矛盾の質問で、見つけた組が LLM への文脈に入っていなかった。
- 文脈の出典が常に `unknown` になっていた（チャンクに `source_path` を持たせていなかった）。

## テスト

```bash
pip install -e ".[dev]"
pytest                 # モデル不要（偽の LLM・埋め込み・固有表現）
pytest -m ollama       # Ollama で qwen2.5:7b と nomic-embed-text を使う
pytest -m models       # GLiNER と sentence-transformers のモデルを取得して使う
```

## ライセンス

AGPL-3.0-or-later（[LICENSE](LICENSE)）。元のプロジェクトの宣言を引き継いでいます。

`examples/notes/` のノートはこのリポジトリのために書いた架空のもので、CC0 とします。`examples/kindle/` のハイライトは、パブリックドメインの英訳（Marcus Aurelius『Meditations』George Long 訳 1862 年、Seneca『Moral Letters to Lucilius』Richard M. Gummere 訳 1917 年）からの引用です。

| 依存 | ライセンス | 使う場面 |
| --- | --- | --- |
| duckdb | MIT | 保存と照会 |
| pydantic | MIT | データモデル、JSON の検証 |
| httpx | BSD-3-Clause | Ollama などへの HTTP |
| python-frontmatter | MIT | Obsidian の frontmatter |
| python-dateutil | Apache-2.0 / BSD-3-Clause | 日付の解釈 |
| gliner（`[gliner]`） | Apache-2.0 | 固有表現 |
| sentence-transformers（`[st]`） | Apache-2.0 | 手元の埋め込み |
| chromadb（`[chroma]`） | Apache-2.0 | 別のベクトル置き場 |

| モデル（同梱しない） | ライセンス | 既定で使う場所 |
| --- | --- | --- |
| `urchade/gliner_medium-v2.1` | Apache-2.0 | `GlinerRecognizer` |
| `qwen2.5:7b`（Qwen2.5-7B-Instruct） | Apache-2.0 | `OllamaLLM`、CLI |
| `nomic-embed-text`（nomic-embed-text-v1.5） | Apache-2.0 | `OllamaEmbedder`、CLI |
| `intfloat/multilingual-e5-small` | MIT | `SentenceTransformerEmbedder` |

モデルの重みは同梱していません。`ollama pull` と Hugging Face からの初回の自動取得で入ります。
