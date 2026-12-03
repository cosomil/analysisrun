# 並列 Worker の外部コマンドと転送プロトコル v1

端末・streaming 実行では、連続する `map` ステージを一つの MapSegment として Worker に割り当てます。
`ANALYSISRUN_WORKER_COMMAND` を設定すると、解析スクリプトを変更せずに Worker の起動先を切り替えられます。
Notebook の `map` は Notebook 内で逐次実行されます。

## 起動コマンドの設定

```sh
export ANALYSISRUN_WORKER_COMMAND='["/app/analyzer", "invoke-worker"]'
export ANALYSISRUN_MAX_WORKERS=2
/app/.venv/bin/python /app/analysis.py
```

`ANALYSISRUN_WORKER_COMMAND` は空でない JSON 文字列配列です。先頭要素が実行ファイルで、残りの要素が引数です。
空の実行ファイル名、NUL を含む文字列、不正な JSON や配列は設定エラーになります。
シェル展開は行わず、各要素をそのまま実行ファイル名・引数として渡します。
別の Python でローカル Worker を起動する設定例は `["/app/worker-venv/bin/python", "/app/analysis.py"]` です。
設定を解除すると、親と同じ Python 実行ファイルと元の解析エントリーポイントで起動します。

親はコマンドに `ANALYSISRUN_PROCESS_ROLE=parallel-worker` を渡します。
`ANALYSISRUN_MAX_WORKERS` は一つの MapSegment で同時に起動するコマンドの上限です。
正の整数を指定でき、既定は `os.process_cpu_count() or 1` です。
各コマンドには一つ以上のレーンが割り当てられます。

## WorkerRequest と WorkerResponse

stdin には WorkerRequest TAR、stdout には WorkerResponse TAR を流します。
どちらも非圧縮で、データエントリは通常ファイルです。末尾は 512 バイトのゼロブロック 2 個で終端し、
追加のゼロパディングがある場合も 512 バイト境界に揃えます。診断ログは stderr に書きます。
解析スクリプト自体の streaming 入出力には、別の形式が適用されます。
[Streaming 入出力プロトコル](streaming.md)

### WorkerRequest（stdin）

| エントリ | 内容 |
| --- | --- |
| `request.json` | UTF-8 の JSON メタデータ |
| `params.pkl` | 解析パラメーター |
| `synthesized.pkl` | 親の最新の `synthesize` 結果 |
| `lanes/<lane_id>/value.pkl` | 担当レーンごとの MapSegment 開始時点の値 |

pickle エントリは値が `None` の場合も必要です。親は要求の送信後に stdin を閉じます。
Worker は要求を EOF まで読んでから応答を開始します。

```json
{
  "protocol_version": 1,
  "manifest": "{\"stages\":[{\"callable\":[\"<entrypoint>\",\"analyze\"],\"kind\":\"map\"},{\"callable\":[\"<entrypoint>\",\"finalize\"],\"kind\":\"finalize\"}],\"version\":1}",
  "stage_start": 0,
  "stage_end": 1,
  "lanes": [
    {
      "lane_id": 2,
      "data_name": "batch/02",
      "sample_name": "QC",
      "input_path": "/tmp/analysisrun-pipeline-example/2.pkl"
    }
  ]
}
```

- `manifest` は Pipeline 全体を表す正規化済み JSON の**文字列**です。順序付きの `stages` に
  ステージ種別と callable の `[__module__, __qualname__]` を記録し、`__main__` は `<entrypoint>` に置き換えます。
  Manifest 自体の `version` は転送の `protocol_version` とは独立しています。
  Worker が再構築した全 Manifest と完全一致する必要があります。
- `[stage_start, stage_end)` は全ステージ列上の 0 始まりの半開区間です。整数で範囲を指定し、
  区間には一つ以上の `map` が必要です。
- `lane_id` は実行全体で対象順に 0 から割り当てる整数です。担当レーンだけを渡す際も再採番しません。
  TAR のパスにはこの ID を使い、`data_name` と `sample_name` は要求メタデータで渡します。

### WorkerResponse（stdout）と終了状態

| エントリ | 内容 |
| --- | --- |
| `lanes/<lane_id>/images/<image_name>` | 画像バイト列。画像種別は PAX ヘッダーの `image_type` |
| `lanes/<lane_id>/value.pkl` | 担当レーンの MapSegment 最終値。正常時は全担当レーンにつき一つずつ必須 |
| `error.json` | Worker が構造化できたエラー。UTF-8 の JSON |

画像と値は生成できた順に流します。成功には正常な TAR 終端、全担当レーンの値、終了コード 0 が必要です。
親は画像と値を到着時に反映し、全コマンドの成功を確認してから次のステージへ進みます。
起動失敗、非ゼロ終了、`error.json`、壊れた TAR、担当外・欠損・重複の値は実行失敗になります。
失敗までに受信済みの画像や値は保持します。

`error.json` には `protocol_version`（1）、`lane_id`、`data_name`、`sample_name`、
`stage_kind`（`"map"`）、全定義における `stage_index`、`error_type`、`message`、`traceback` が入ります。
担当レーンやステージが確定する前のエラーでは、対応する項目は `null` になります。
コマンド側の通信障害などで構造化応答を送れない場合も、stderr に診断を書き、非ゼロで終了します。

## Snapshot の寿命とアダプターの責務

`lanes[].input_path` は親のローカルファイルシステム上の絶対パスです。ファイルには、担当レーンの
入力を格納した NamedTuple 全体が pickle で保存されています。親は `preprocess` の直後
（省略時は実行開始時）に入力を確定し、すべての MapSegment で同じファイルを使います。
外部コマンドはファイルを読み取れます。変更・削除は禁止です。
親は正常時も失敗・中断時も、起動したコマンドの回収が終わるまでファイルを保持します。

リモート実行では、外部コマンドとリモート側のアダプターで次の処理を行います。

1. 要求を読み、担当レーンの Snapshot ファイルをリモートの Worker が読める場所へコピーする。
2. `request.json` の `lanes[].input_path` を配置先の絶対パスへ置き換えて TAR を作り直す。
   Snapshot と各 `.pkl` エントリはバイト列のまま扱う。
3. `ANALYSISRUN_PROCESS_ROLE=parallel-worker` を設定して解析エントリーポイントを起動し、要求 TAR を stdin に送って閉じる。
4. 応答 TAR を逐次中継し、stderr の診断と終了状態を親へ返す。

親は中断時に起動したコマンドを停止・回収します。アダプターは、自分が起動した子の停止と
パイプの解放、リモート計算の中断・タイムアウト、転送先の一時ファイルの削除を管理してください。
通信方式や認証もアダプターが担当します。

pickle は読み込み時に任意コードを実行し得るため、信頼済みの実行環境間だけで使用してください。
親と Worker の解析コード、Python、依存関係、および pickle が参照する型の互換性は呼び出し側が確保します。
