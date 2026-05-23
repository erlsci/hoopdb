# Track 2 Retrieval-Quality Eval Harness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pure-Erlang chunker + retrieval-quality evaluation harness under `workbench/eval_track2/` that measures BM25 vs exact-vector vs hybrid retrieval across multiple chunking strategies on the Cesarini & Vinoski Erlang/OTP textbook corpus, and produces a cost-framed verdict on whether the vector path earns its keep as primary retriever.

**Architecture:** Standalone rebar3 project at `workbench/eval_track2/` lifting `barrel_vectordb_bm25` (Apache-2.0). Pure-Erlang chunker behaviour with two strategies (fixed-window baseline + Markdown-structure-aware). Exact float32 brute-force vector k-NN against committed pre-registered query embeddings. RRF + linear fusion with parameter sweep. Embeddings regenerated offline via a pinned-model Python instrument (`priv/embed/`), with fixtures **gitignored** (corpus is © O'Reilly 2016 — read in place, never commit chunks or embeddings). Runner produces machine-readable `results/grid.terms` + human-readable `results/report.md`.

**Tech Stack:** Erlang/OTP 25+ (matches DESIGN.md locked min), rebar3, EUnit, lifted `barrel_vectordb_bm25`. Python 3 + sentence-transformers (pinned `all-mpnet-base-v2`) as the offline embedding instrument only. Bash for the one-command runner.

**Licensing posture (load-bearing):** Cesarini & Vinoski, *Designing for Scalability with Erlang/OTP* (O'Reilly, 2016) is © all rights reserved. Corpus stays at `priv/ai/erlang/sources/md/design-scale-erlang-otp/` (already on disk; symlinked from `ai-engineering` repo). **Never** commit chapter text, chunk extracts, or derived embeddings. `_chunks/`, `_fixtures/`, `results/` all gitignored. Reproducibility = committed regenerate script + pinned model + pinned corpus path.

**Pre-registration discipline (Boundary 4):** Tasks 1–18 build chunker + harness against a tiny synthetic test corpus only. Task 19 produces a query-set template for Duncan to hand-judge. Task 20 commits the locked judgments. **No retriever output is ever scored against the real judgments before Task 20 lands.** After Task 20: no judgment edits.

---

## File Structure

All paths relative to `/Users/oubiwann/lab/erlsci/hoopdb/`.

**Created by this plan:**

```
workbench/eval_track2/
├── rebar.config
├── README.md
├── .gitignore
├── bin/
│   ├── run-eval.sh                  # one-command runner
│   └── regenerate-embeddings.sh     # offline regeneration
├── src/
│   ├── eval_track2.app.src
│   ├── eval_tokens.erl              # tokenizer (mirrors BM25's regex)
│   ├── eval_md.erl                  # Markdown structural parsing
│   ├── eval_chunker.erl             # behaviour: chunk/2 -> [chunk()]
│   ├── eval_chunker_fixed.erl       # fixed-window baseline
│   ├── eval_chunker_struct.erl      # structure-aware (heading/section)
│   ├── eval_corpus.erl              # enumerate + read corpus files
│   ├── eval_judgments.erl           # load committed query+judgment set
│   ├── eval_fixtures.erl            # load packed embedding binaries
│   ├── eval_bm25.erl                # wrap lifted BM25 over chunks
│   ├── eval_vector.erl              # exact float32 brute-force k-NN
│   ├── eval_fusion.erl              # RRF + linear, with sweeps
│   ├── eval_metrics.erl             # P@K, R@K, nDCG@K, MRR
│   ├── eval_dump.erl                # write chunks + queries for Python
│   ├── eval_runner.erl              # one-command grid runner
│   └── eval_report.erl              # write grid.terms + report.md
├── lib/barrel_vectordb_bm25.erl     # lifted (Apache-2.0 header preserved)
├── priv/
│   ├── embed/
│   │   ├── requirements.txt         # pinned: sentence-transformers==<v>
│   │   ├── embed.py                 # regenerate step
│   │   └── README.md
│   └── judgments/
│       ├── queries.template.terms   # blank template (committed)
│       └── queries.terms            # the locked judgments (committed in Task 20)
└── test/
    ├── eval_tokens_tests.erl
    ├── eval_md_tests.erl
    ├── eval_chunker_fixed_tests.erl
    ├── eval_chunker_struct_tests.erl
    ├── eval_metrics_tests.erl
    ├── eval_fusion_tests.erl
    ├── eval_vector_tests.erl
    └── data/
        └── tiny_corpus.md           # synthetic, MIT-headed, for unit tests
```

**Read in place (never committed):**
- Corpus: `priv/ai/erlang/sources/md/design-scale-erlang-otp/*.md`

**Local-only, gitignored (never committed):**
- `workbench/eval_track2/_chunks/`
- `workbench/eval_track2/_fixtures/`
- `workbench/eval_track2/results/`

---

## Conventions used in this plan

- **chunk_id**: `<<Strategy:1/binary, $:, SourceBasename/binary, $:, Start/integer, $-, End/integer>>` then SHA-256, base16 lowercase, first 16 hex chars. Deterministic, strategy-scoped, locatable.
- **Token**: BM25's regex split, `re:split(Lowered, <<"[^a-zA-Z0-9]+">>, [{return, binary}, trim])`.
- **Strategies (atoms)**: `fixed`, `struct`.
- **Retrievers (atoms)**: `bm25`, `vector`, `{rrf, K}` (K∈{30,60,90}), `{linear, Alpha}` (Alpha∈{0.0,0.25,0.5,0.75,1.0}).
- **Top-K**: harness always retrieves K=20 internally; metrics computed at K=5, K=10.
- **Embedding format on disk** (`_fixtures/<name>.bin`):
  ```
  <<NumVecs:32/big-unsigned,
    Dim:16/big-unsigned,
    (Repeated NumVecs times:
       IdLen:16/big-unsigned,
       Id:IdLen/binary,
       Vec:(Dim*4)/binary)        %% Dim float32-little values
   /binary>>
  ```
- **Erlang style**: follow `priv/ai/erlang/SKILL.md` and the loaded guides. Snake_case modules/functions, CamelCase vars, `-spec` on every export, no `if`, no `-import`, no code macros, tagged returns, let-it-crash interior.

---

## Task 1: Project skeleton + lift BM25

**Files:**
- Create: `workbench/eval_track2/rebar.config`
- Create: `workbench/eval_track2/src/eval_track2.app.src`
- Create: `workbench/eval_track2/.gitignore`
- Create: `workbench/eval_track2/lib/barrel_vectordb_bm25.erl` (lifted, header preserved)
- Create: `workbench/eval_track2/README.md`

- [ ] **Step 1: Create rebar.config**

`workbench/eval_track2/rebar.config`:
```erlang
{erl_opts, [debug_info, warnings_as_errors]}.
{deps, []}.

{src_dirs, ["src", "lib"]}.

{eunit_opts, [verbose]}.

{shell, [{apps, [eval_track2]}]}.

{xref_checks, [undefined_function_calls, undefined_functions,
               locals_not_used, deprecated_function_calls,
               deprecated_functions]}.
```

- [ ] **Step 2: Create app.src**

`workbench/eval_track2/src/eval_track2.app.src`:
```erlang
{application, eval_track2,
 [{description, "hoopdb Track 2 — retrieval quality eval harness"},
  {vsn, "0.1.0"},
  {registered, []},
  {applications, [kernel, stdlib, crypto]},
  {env, []},
  {modules, []},
  {licenses, ["Apache-2.0"]},
  {links, []}]}.
```

- [ ] **Step 3: Create .gitignore**

`workbench/eval_track2/.gitignore`:
```
_build/
_chunks/
_fixtures/
results/
priv/embed/.venv/
*.beam
*.dump
erl_crash.dump
```

- [ ] **Step 4: Lift barrel_vectordb_bm25**

Copy verbatim from `workbench/barrel_vectordb/src/barrel_vectordb_bm25.erl` to `workbench/eval_track2/lib/barrel_vectordb_bm25.erl`. **Preserve the Apache-2.0 header**. No code changes.

```bash
cp workbench/barrel_vectordb/src/barrel_vectordb_bm25.erl \
   workbench/eval_track2/lib/barrel_vectordb_bm25.erl
```

- [ ] **Step 5: Write a stub README**

`workbench/eval_track2/README.md`:
```markdown
# eval_track2 — Retrieval Quality Eval Harness

Track 2 of the hoopdb 0.1 inception. Measures Markdown chunking strategies ×
retrievers (BM25, exact vector, hybrid) on the Cesarini & Vinoski Erlang/OTP
textbook corpus.

See `docs/superpowers/plans/2026-05-23-eval-track2-retrieval-quality.md` for
the implementation plan and `workbench/CC-PROMPT-track2-retrieval-quality.md`
+ `workbench/CDC-PROMPT-track2-retrieval-quality.md` for the briefs.

## Licensing

Corpus is © 2016 O'Reilly (Cesarini & Vinoski, *Designing for Scalability with
Erlang/OTP*). Read in place at
`priv/ai/erlang/sources/md/design-scale-erlang-otp/`. **Never** commit chapter
text, chunk extracts, or derived embeddings. `_chunks/`, `_fixtures/`,
`results/` are gitignored.

Lifted `lib/barrel_vectordb_bm25.erl` is Apache-2.0 (Benoit Chesneau / barrel-db);
the original header is preserved.

## Running

```bash
bin/regenerate-embeddings.sh    # offline; needs Python + pinned model
bin/run-eval.sh                  # the eval, against committed judgments
```
```

- [ ] **Step 6: Verify it compiles**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile
```
Expected: `===> Verifying dependencies...` followed by `===> Analyzing applications...` and `===> Compiling eval_track2` with **zero warnings** (warnings_as_errors is on). The lifted `barrel_vectordb_bm25.erl` compiles unchanged.

- [ ] **Step 7: Commit**

```bash
git add workbench/eval_track2/rebar.config \
        workbench/eval_track2/src/eval_track2.app.src \
        workbench/eval_track2/.gitignore \
        workbench/eval_track2/lib/barrel_vectordb_bm25.erl \
        workbench/eval_track2/README.md
git commit -m "eval_track2: project skeleton + lift barrel_vectordb_bm25

Apache-2.0 header preserved on the lifted module per DESIGN.md attribution
policy and CDC brief Boundary 3."
```

---

## Task 2: Tokenizer (mirrors BM25)

**Files:**
- Create: `workbench/eval_track2/src/eval_tokens.erl`
- Test: `workbench/eval_track2/test/eval_tokens_tests.erl`

Rationale: chunk size is measured in *tokens*. To make "≈512 tokens" mean what BM25 sees, we use the same regex split. Re-implement (BM25's is private) and unit-test cross-checked against BM25.

- [ ] **Step 1: Write the failing tests**

`workbench/eval_track2/test/eval_tokens_tests.erl`:
```erlang
-module(eval_tokens_tests).
-include_lib("eunit/include/eunit.hrl").

empty_test() ->
    ?assertEqual([], eval_tokens:tokenize(<<>>)).

whitespace_test() ->
    ?assertEqual([], eval_tokens:tokenize(<<"   \n\t  ">>)).

simple_test() ->
    ?assertEqual([<<"hello">>, <<"world">>],
                 eval_tokens:tokenize(<<"Hello, World!">>)).

lowercase_test() ->
    ?assertEqual([<<"abc">>, <<"def">>],
                 eval_tokens:tokenize(<<"ABC def">>)).

alphanumeric_test() ->
    ?assertEqual([<<"foo123">>, <<"bar">>],
                 eval_tokens:tokenize(<<"foo123 bar">>)).

matches_bm25_test() ->
    %% Cross-check: our tokenizer must produce the same tokens BM25 sees.
    Text = <<"Erlang/OTP is great for fault-tolerant systems.">>,
    Ours = eval_tokens:tokenize(Text),
    %% BM25's tokenize/2 is private; we mirror its regex exactly.
    %% Expected: lowercased, split on [^a-zA-Z0-9]+.
    ?assertEqual([<<"erlang">>, <<"otp">>, <<"is">>, <<"great">>,
                  <<"for">>, <<"fault">>, <<"tolerant">>, <<"systems">>],
                 Ours).

count_test() ->
    ?assertEqual(3, eval_tokens:count(<<"foo bar baz">>)),
    ?assertEqual(0, eval_tokens:count(<<>>)).
```

- [ ] **Step 2: Run tests — expect FAIL**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_tokens_tests
```
Expected: `undefined function eval_tokens:tokenize/1`.

- [ ] **Step 3: Implement eval_tokens**

`workbench/eval_track2/src/eval_tokens.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Tokenizer used for chunk sizing and BM25-comparable text ops.
%%% Mirrors barrel_vectordb_bm25's internal tokenizer (private there).
%%% Lowercased, split on [^a-zA-Z0-9]+.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_tokens).

-export([tokenize/1, count/1]).

-export_type([token/0]).

-type token() :: binary().

-spec tokenize(binary()) -> [token()].
tokenize(<<>>) ->
    [];
tokenize(Text) when is_binary(Text) ->
    Lowered = string:lowercase(Text),
    re:split(Lowered, <<"[^a-zA-Z0-9]+">>, [{return, binary}, trim]).

-spec count(binary()) -> non_neg_integer().
count(Text) ->
    length(tokenize(Text)).
```

- [ ] **Step 4: Run tests — expect PASS**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_tokens_tests
```
Expected: `All 7 tests passed.`

- [ ] **Step 5: Commit**

```bash
git add workbench/eval_track2/src/eval_tokens.erl \
        workbench/eval_track2/test/eval_tokens_tests.erl
git commit -m "eval_track2: tokenize/count mirroring BM25's regex"
```

---

## Task 3: Markdown structural parser

**Files:**
- Create: `workbench/eval_track2/src/eval_md.erl`
- Test: `workbench/eval_track2/test/eval_md_tests.erl`
- Test data: `workbench/eval_track2/test/data/tiny_corpus.md`

Goal: parse Markdown into a flat list of blocks tagged by type and heading-path context, so chunkers can pick boundaries (heading/section/paragraph) without re-parsing. Real-world structure observed in the corpus: YAML frontmatter (`---\n...\n---`), `# **Heading**` style (bold-wrapped), nested `##`/`###`, paragraphs separated by blank lines, fenced code blocks (```` ``` ````), HTML spans (`<span ...>...</span>` interspersed in prose — kept as part of the paragraph, not split out).

- [ ] **Step 1: Create the test data**

`workbench/eval_track2/test/data/tiny_corpus.md`:
```markdown
---
title: Test Doc
chapter_number: 0
---

# Chapter Zero

Intro paragraph one.

Intro paragraph two has more words in it.

## Section A

Section A first paragraph.

### Subsection A.1

Sub paragraph.

## Section B

Section B paragraph.

```erlang
code_block() -> ok.
```

After-code paragraph.
```

- [ ] **Step 2: Write failing tests**

`workbench/eval_track2/test/eval_md_tests.erl`:
```erlang
-module(eval_md_tests).
-include_lib("eunit/include/eunit.hrl").

-define(FIXTURE, "test/data/tiny_corpus.md").

tiny_corpus() ->
    {ok, B} = file:read_file(?FIXTURE),
    B.

%% Frontmatter should be stripped, not emitted as a block.
strips_frontmatter_test() ->
    Blocks = eval_md:parse(tiny_corpus()),
    %% No block should contain the YAML keys.
    lists:foreach(
      fun(#{text := T}) ->
              ?assertNot(binary:match(T, <<"chapter_number">>) =/= nomatch)
      end,
      Blocks).

heading_path_propagates_test() ->
    Blocks = eval_md:parse(tiny_corpus()),
    %% Find the "Sub paragraph." block — must have full heading path.
    [Sub] = [B || #{text := T} = B <- Blocks,
                  binary:match(T, <<"Sub paragraph.">>) =/= nomatch],
    ?assertEqual([<<"Chapter Zero">>, <<"Section A">>, <<"Subsection A.1">>],
                 maps:get(heading_path, Sub)).

heading_text_unwraps_bold_test() ->
    %% "# **Supervisors**" (corpus style) -> heading text "Supervisors".
    Blocks = eval_md:parse(<<"# **Supervisors**\n\nBody.\n">>),
    [BodyBlock] = [B || #{type := paragraph} = B <- Blocks],
    ?assertEqual([<<"Supervisors">>], maps:get(heading_path, BodyBlock)).

block_types_test() ->
    Blocks = eval_md:parse(tiny_corpus()),
    Types = [maps:get(type, B) || B <- Blocks],
    ?assert(lists:member(paragraph, Types)),
    ?assert(lists:member(code, Types)).

char_ranges_monotonic_test() ->
    Blocks = eval_md:parse(tiny_corpus()),
    Ranges = [maps:get(char_range, B) || B <- Blocks],
    %% Ranges should be in source order and non-overlapping.
    lists:foldl(
      fun({S, E}, PrevEnd) ->
              ?assert(S >= PrevEnd),
              ?assert(E > S),
              E
      end,
      0,
      Ranges).
```

- [ ] **Step 3: Run tests — expect FAIL**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_md_tests
```
Expected: `undefined function eval_md:parse/1`.

- [ ] **Step 4: Implement eval_md**

`workbench/eval_track2/src/eval_md.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Markdown structural parser tuned for the corpus.
%%%
%%% Output: a flat list of #{type, text, heading_path, char_range} blocks,
%%% in source order. The parser strips YAML frontmatter, unwraps
%%% bold-styled headings (`# **Text**` -> `Text`), tracks the current
%%% heading path (depth = `#` count, 1..6), splits on blank lines into
%%% paragraphs, and keeps fenced code blocks intact as `type => code`.
%%%
%%% Inline HTML spans (e.g. `<span id="page-188-0"></span>`) are NOT
%%% extracted into separate blocks; they remain in their host paragraph.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_md).

-export([parse/1]).

-export_type([block/0]).

-type block_type() :: paragraph | code.
-type block() :: #{type        := block_type(),
                   text        := binary(),
                   heading_path := [binary()],
                   char_range  := {non_neg_integer(), non_neg_integer()}}.

-spec parse(binary()) -> [block()].
parse(Source) when is_binary(Source) ->
    {Body, BodyOffset} = strip_frontmatter(Source),
    Lines = split_lines_with_offsets(Body, BodyOffset),
    walk(Lines, [], []).

%% ------------------------------------------------------------
%% Frontmatter (YAML between leading --- ... --- lines).
%% Returns {RemainingBinary, OffsetIntoOriginal}.
%% ------------------------------------------------------------
strip_frontmatter(<<"---\n", Rest/binary>>) ->
    case binary:match(Rest, <<"\n---\n">>) of
        {Pos, 5} ->
            BodyStart = Pos + 5,    %% length of "\n---\n"
            <<_FM:Pos/binary, "\n---\n", Body/binary>> = Rest,
            %% Offset into ORIGINAL = 4 ("---\n") + Pos + 5.
            {Body, 4 + BodyStart};
        _ ->
            {Rest, 4}
    end;
strip_frontmatter(Src) ->
    {Src, 0}.

%% ------------------------------------------------------------
%% Line splitting that preserves byte offsets into the original.
%% Each element: {Offset, Line :: binary()} (Line excludes the \n).
%% ------------------------------------------------------------
split_lines_with_offsets(Bin, BaseOffset) ->
    split_lines_with_offsets(Bin, BaseOffset, []).

split_lines_with_offsets(<<>>, _Off, Acc) ->
    lists:reverse(Acc);
split_lines_with_offsets(Bin, Off, Acc) ->
    case binary:match(Bin, <<"\n">>) of
        nomatch ->
            lists:reverse([{Off, Bin} | Acc]);
        {Pos, 1} ->
            <<Line:Pos/binary, "\n", Rest/binary>> = Bin,
            split_lines_with_offsets(Rest, Off + Pos + 1, [{Off, Line} | Acc])
    end.

%% ------------------------------------------------------------
%% State machine: walk lines, building blocks.
%% HeadingStack: [{Depth, Text}, ...] from current down.
%% ------------------------------------------------------------
walk([], _Hdrs, Acc) ->
    lists:reverse(Acc);
walk([{_Off, <<"```", _/binary>> = Fence} | Rest], Hdrs, Acc) ->
    %% Code fence: collect until matching fence.
    {CodeBlock, Rest1} = collect_code_block(Fence, Rest),
    Acc1 = case CodeBlock of
               none -> Acc;
               Block -> [Block#{heading_path => headings(Hdrs)} | Acc]
           end,
    walk(Rest1, Hdrs, Acc1);
walk([{Off, Line} | Rest], Hdrs, Acc) ->
    case classify(Line) of
        {heading, Depth, Text} ->
            Hdrs1 = push_heading(Depth, Text, Hdrs),
            walk(Rest, Hdrs1, Acc);
        blank ->
            walk(Rest, Hdrs, Acc);
        {prose, _} ->
            {ParaText, ParaStart, ParaEnd, Rest1} =
                collect_paragraph(Off, Line, Rest),
            Block = #{type => paragraph,
                      text => ParaText,
                      heading_path => headings(Hdrs),
                      char_range => {ParaStart, ParaEnd}},
            walk(Rest1, Hdrs, [Block | Acc])
    end.

classify(<<"#", _/binary>> = Line) ->
    {Depth, Rest} = count_hashes(Line, 0),
    Trimmed = trim(Rest),
    {heading, Depth, unwrap_heading(Trimmed)};
classify(Line) ->
    case trim(Line) of
        <<>> -> blank;
        T    -> {prose, T}
    end.

count_hashes(<<"#", Rest/binary>>, N) -> count_hashes(Rest, N + 1);
count_hashes(Rest, N)                 -> {N, Rest}.

%% Heading text often comes as "**Text**" in the corpus; strip the bold.
unwrap_heading(<<"**", Rest/binary>>) ->
    Sz = byte_size(Rest),
    case Sz >= 2 andalso binary:part(Rest, Sz - 2, 2) of
        <<"**">> -> binary:part(Rest, 0, Sz - 2);
        _        -> <<"**", Rest/binary>>
    end;
unwrap_heading(Other) ->
    Other.

trim(B) ->
    iolist_to_binary(string:trim(B)).

push_heading(Depth, Text, Hdrs) ->
    %% Drop stack entries at or deeper than Depth, then push.
    Kept = [{D, T} || {D, T} <- Hdrs, D < Depth],
    [{Depth, Text} | Kept].

headings(Hdrs) ->
    %% Stack is most-recent-first; reverse to root-to-leaf for the path.
    [T || {_, T} <- lists:reverse(Hdrs)].

%% Collect a paragraph: consecutive non-blank, non-heading, non-fence lines.
collect_paragraph(StartOff, FirstLine, Lines) ->
    collect_paragraph(StartOff,
                      StartOff + byte_size(FirstLine),
                      [FirstLine],
                      Lines).

collect_paragraph(Start, End, AccLines, []) ->
    {iolist_to_binary(lists:reverse(intersperse(AccLines, <<"\n">>))),
     Start, End, []};
collect_paragraph(Start, End, AccLines, [{Off, Line} | Rest] = All) ->
    case classify(Line) of
        {prose, _} ->
            collect_paragraph(Start, Off + byte_size(Line),
                              [Line | AccLines], Rest);
        _ ->
            {iolist_to_binary(lists:reverse(intersperse(AccLines, <<"\n">>))),
             Start, End, All}
    end.

intersperse([], _Sep)      -> [];
intersperse([X], _Sep)     -> [X];
intersperse([X | Xs], Sep) -> [X, Sep | intersperse(Xs, Sep)].

%% Code block: read lines until a closing ``` (any leading info string ok).
collect_code_block(_OpenFence, Lines) ->
    collect_code_block_lines(Lines, []).

collect_code_block_lines([], Acc) ->
    %% Unclosed fence — treat collected text as one code block at the
    %% range we can infer (start of first acc line to end of last).
    case Acc of
        [] ->
            {none, []};
        _ ->
            [{StartOff, _} | _] = lists:reverse(Acc),
            {LastOff, LastLine} = hd(Acc),
            Text = iolist_to_binary(
                     lists:reverse(intersperse([L || {_, L} <- Acc],
                                               <<"\n">>))),
            {#{type => code, text => Text,
               char_range => {StartOff, LastOff + byte_size(LastLine)}},
             []}
    end;
collect_code_block_lines([{Off, <<"```", _/binary>> = _Close} | Rest], Acc) ->
    case Acc of
        [] ->
            {none, Rest};
        _ ->
            [{StartOff, _} | _] = lists:reverse(Acc),
            Text = iolist_to_binary(
                     lists:reverse(intersperse([L || {_, L} <- Acc],
                                               <<"\n">>))),
            {#{type => code, text => Text,
               char_range => {StartOff, Off}},
             Rest}
    end;
collect_code_block_lines([Line | Rest], Acc) ->
    collect_code_block_lines(Rest, [Line | Acc]).
```

- [ ] **Step 5: Run tests — expect PASS**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_md_tests
```
Expected: `All 5 tests passed.`

- [ ] **Step 6: Commit**

```bash
git add workbench/eval_track2/src/eval_md.erl \
        workbench/eval_track2/test/eval_md_tests.erl \
        workbench/eval_track2/test/data/tiny_corpus.md
git commit -m "eval_track2: Markdown structural parser

Strips YAML frontmatter, unwraps **bold** headings, tracks heading path,
splits paragraphs on blank lines, preserves fenced code blocks. Tracks
byte char_range for provenance."
```

---

## Task 4: Chunker behaviour + chunk type

**Files:**
- Create: `workbench/eval_track2/src/eval_chunker.erl`

This is a behaviour module + the shared chunk type + the chunk_id helper.

- [ ] **Step 1: Implement eval_chunker**

`workbench/eval_track2/src/eval_chunker.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Chunker behaviour + shared chunk() type + chunk_id helper.
%%%
%%% Strategies implement:
%%%   chunk(Markdown :: binary(), Opts :: map()) -> [chunk()].
%%%
%%% Callers thread `source_basename` through Opts so chunk_id is stable
%%% across runs and locatable in the corpus.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_chunker).

-export([chunk_id/4, normalize/2]).

-export_type([chunk/0, strategy/0]).

-type strategy() :: atom().
-type chunk() :: #{chunk_id     := binary(),
                   source_file  := binary(),
                   strategy     := strategy(),
                   heading_path := [binary()],
                   char_range   := {non_neg_integer(), non_neg_integer()},
                   token_count  := non_neg_integer(),
                   text         := binary()}.

-callback chunk(Markdown :: binary(), Opts :: map()) -> [chunk()].

%% @doc Deterministic chunk id: SHA-256 of "<strategy>:<basename>:<start>-<end>",
%% base16 lowercase, first 16 hex chars.
-spec chunk_id(strategy(), binary(),
               non_neg_integer(), non_neg_integer()) -> binary().
chunk_id(Strategy, SourceBasename, Start, End) ->
    Key = iolist_to_binary([atom_to_binary(Strategy, utf8), $:,
                            SourceBasename, $:,
                            integer_to_binary(Start), $-,
                            integer_to_binary(End)]),
    Digest = crypto:hash(sha256, Key),
    Hex = binary:encode_hex(Digest, lowercase),
    binary:part(Hex, 0, 16).

%% @doc Fill in shared fields (chunk_id, source_file, strategy, token_count)
%% given a partial chunk that already has heading_path, char_range, text.
-spec normalize(strategy(), [#{atom() => term()}]) -> [chunk()].
normalize(Strategy, Partials) ->
    [begin
         #{source_file := SF, char_range := {S, E}, text := T} = P,
         Base = filename:basename(SF),
         P#{strategy => Strategy,
            chunk_id => chunk_id(Strategy, Base, S, E),
            token_count => eval_tokens:count(T)}
     end || P <- Partials].
```

- [ ] **Step 2: Compile-only check**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile
```
Expected: clean compile, zero warnings.

- [ ] **Step 3: Commit**

```bash
git add workbench/eval_track2/src/eval_chunker.erl
git commit -m "eval_track2: chunker behaviour + chunk_id helper

SHA-256-truncated chunk ids keyed on strategy+source+range for
deterministic, locatable, strategy-scoped identifiers."
```

---

## Task 5: Fixed-window chunker (baseline)

**Files:**
- Create: `workbench/eval_track2/src/eval_chunker_fixed.erl`
- Test: `workbench/eval_track2/test/eval_chunker_fixed_tests.erl`

Structure-blind ~512-token windows with overlap. The control.

- [ ] **Step 1: Write failing tests**

`workbench/eval_track2/test/eval_chunker_fixed_tests.erl`:
```erlang
-module(eval_chunker_fixed_tests).
-include_lib("eunit/include/eunit.hrl").

opts(WS, OL) ->
    #{source_file => <<"test.md">>,
      window_tokens => WS,
      overlap_tokens => OL}.

empty_test() ->
    ?assertEqual([], eval_chunker_fixed:chunk(<<>>, opts(10, 2))).

short_text_one_chunk_test() ->
    Text = <<"one two three four five">>,
    [Chunk] = eval_chunker_fixed:chunk(Text, opts(10, 2)),
    ?assertEqual(5, maps:get(token_count, Chunk)),
    ?assertEqual([], maps:get(heading_path, Chunk)),
    ?assertEqual(<<"test.md">>, maps:get(source_file, Chunk)),
    ?assertEqual(fixed, maps:get(strategy, Chunk)).

multiple_windows_test() ->
    %% 12 tokens, window=4, overlap=1 -> windows at token offsets
    %% 0..4, 3..7, 6..10, 9..12 -> 4 chunks.
    Text = <<"a b c d e f g h i j k l">>,
    Chunks = eval_chunker_fixed:chunk(Text, opts(4, 1)),
    ?assertEqual(4, length(Chunks)),
    %% Token counts are between 3 and 4 (last may be short).
    lists:foreach(
      fun(C) ->
              TC = maps:get(token_count, C),
              ?assert(TC >= 1 andalso TC =< 4)
      end,
      Chunks).

chunk_ids_unique_test() ->
    Text = <<"a b c d e f g h i j k l">>,
    Chunks = eval_chunker_fixed:chunk(Text, opts(4, 1)),
    Ids = [maps:get(chunk_id, C) || C <- Chunks],
    ?assertEqual(length(Ids), length(lists:usort(Ids))).

chunk_ids_deterministic_test() ->
    Text = <<"a b c d e f g h i j k l">>,
    [C1 | _] = eval_chunker_fixed:chunk(Text, opts(4, 1)),
    [C2 | _] = eval_chunker_fixed:chunk(Text, opts(4, 1)),
    ?assertEqual(maps:get(chunk_id, C1), maps:get(chunk_id, C2)).

zero_overlap_test() ->
    %% 10 tokens, window=5, overlap=0 -> 2 chunks, non-overlapping.
    Text = <<"a b c d e f g h i j">>,
    Chunks = eval_chunker_fixed:chunk(Text, opts(5, 0)),
    ?assertEqual(2, length(Chunks)).
```

- [ ] **Step 2: Run tests — expect FAIL**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_chunker_fixed_tests
```
Expected: `undefined function eval_chunker_fixed:chunk/2`.

- [ ] **Step 3: Implement eval_chunker_fixed**

`workbench/eval_track2/src/eval_chunker_fixed.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Fixed-window chunker (structure-blind baseline).
%%%
%%% Tokenizes the whole document once, then slides a window of size
%%% `window_tokens` with `overlap_tokens` overlap. Each chunk's
%%% char_range covers the byte span from the first token's start to
%%% the last token's end in the source.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_chunker_fixed).
-behaviour(eval_chunker).

-export([chunk/2]).

-spec chunk(binary(), map()) -> [eval_chunker:chunk()].
chunk(<<>>, _Opts) ->
    [];
chunk(Text, Opts) ->
    Source = maps:get(source_file, Opts),
    WS = maps:get(window_tokens, Opts, 512),
    OL = maps:get(overlap_tokens, Opts, 64),
    true = WS > OL,
    Spans = token_spans(Text),
    case Spans of
        [] -> [];
        _  ->
            Windows = windows(Spans, WS, OL),
            Partials =
                [#{source_file => Source,
                   heading_path => [],
                   char_range => {Start, End},
                   text => binary:part(Text, Start, End - Start)}
                 || {Start, End} <- Windows],
            eval_chunker:normalize(fixed, Partials)
    end.

%% Token spans: list of {ByteStart, ByteEnd} for each token in source order.
-spec token_spans(binary()) -> [{non_neg_integer(), non_neg_integer()}].
token_spans(Text) ->
    %% Use the same regex as eval_tokens, but on the ORIGINAL text so byte
    %% offsets are correct (lowercasing in eval_tokens is per-codepoint
    %% safe for the ASCII split charset).
    Matches = re:run(Text, <<"[a-zA-Z0-9]+">>,
                     [global, {capture, first, index}]),
    case Matches of
        nomatch    -> [];
        {match, L} -> [{S, S + N} || [{S, N}] <- L]
    end.

%% Build window ranges over a list of token spans.
-spec windows([{non_neg_integer(), non_neg_integer()}],
              pos_integer(), non_neg_integer()) ->
    [{non_neg_integer(), non_neg_integer()}].
windows(Spans, WS, OL) ->
    Stride = WS - OL,
    windows(Spans, WS, Stride, []).

windows([], _WS, _Stride, Acc) ->
    lists:reverse(Acc);
windows(Spans, WS, Stride, Acc) ->
    Take = take_up_to(Spans, WS),
    case Take of
        [] ->
            lists:reverse(Acc);
        _ ->
            {Start, _} = hd(Take),
            {_, End}   = lists:last(Take),
            Rest       = drop(Spans, Stride),
            Acc1       = [{Start, End} | Acc],
            case length(Take) < WS of
                true  -> lists:reverse(Acc1);   %% last partial window
                false -> windows(Rest, WS, Stride, Acc1)
            end
    end.

take_up_to(L, N) -> lists:sublist(L, N).

drop([], _N)                -> [];
drop(L, 0)                  -> L;
drop([_ | T], N) when N > 0 -> drop(T, N - 1).
```

- [ ] **Step 4: Run tests — expect PASS**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_chunker_fixed_tests
```
Expected: `All 6 tests passed.`

- [ ] **Step 5: Commit**

```bash
git add workbench/eval_track2/src/eval_chunker_fixed.erl \
        workbench/eval_track2/test/eval_chunker_fixed_tests.erl
git commit -m "eval_track2: fixed-window chunker (structure-blind baseline)"
```

---

## Task 6: Structure-aware chunker

**Files:**
- Create: `workbench/eval_track2/src/eval_chunker_struct.erl`
- Test: `workbench/eval_track2/test/eval_chunker_struct_tests.erl`

Strategy: pack `eval_md` blocks into chunks bounded by token budget (`target_tokens`, e.g. 512) but never split a paragraph; emit a new chunk whenever a heading-path change would cross a `split_on_depth` boundary (default: depth 2 = `##` sections), or whenever adding the next block would exceed `target_tokens`. Each chunk carries the heading path of its first block.

- [ ] **Step 1: Write failing tests**

`workbench/eval_track2/test/eval_chunker_struct_tests.erl`:
```erlang
-module(eval_chunker_struct_tests).
-include_lib("eunit/include/eunit.hrl").

opts(TT) ->
    #{source_file => <<"tiny.md">>,
      target_tokens => TT,
      split_on_depth => 2}.

tiny_corpus() ->
    {ok, B} = file:read_file("test/data/tiny_corpus.md"),
    B.

returns_chunks_test() ->
    Chunks = eval_chunker_struct:chunk(tiny_corpus(), opts(50)),
    ?assert(length(Chunks) >= 2).

heading_path_present_test() ->
    Chunks = eval_chunker_struct:chunk(tiny_corpus(), opts(50)),
    lists:foreach(
      fun(C) ->
              ?assert(is_list(maps:get(heading_path, C)))
      end,
      Chunks).

section_boundary_splits_test() ->
    %% With split_on_depth=2 and large target, "Section A" content and
    %% "Section B" content must land in DIFFERENT chunks.
    Chunks = eval_chunker_struct:chunk(tiny_corpus(), opts(10000)),
    SectionAChunks =
        [C || C <- Chunks,
              lists:member(<<"Section A">>, maps:get(heading_path, C))],
    SectionBChunks =
        [C || C <- Chunks,
              lists:member(<<"Section B">>, maps:get(heading_path, C))],
    ?assert(length(SectionAChunks) >= 1),
    ?assert(length(SectionBChunks) >= 1),
    %% No chunk straddles both sections.
    Straddlers =
        [C || C <- Chunks,
              lists:member(<<"Section A">>, maps:get(heading_path, C)),
              lists:member(<<"Section B">>, maps:get(heading_path, C))],
    ?assertEqual([], Straddlers).

token_budget_respected_test() ->
    Chunks = eval_chunker_struct:chunk(tiny_corpus(), opts(20)),
    %% With small budget, no single-paragraph chunk should exceed budget
    %% by more than one paragraph's worth (paragraphs are atomic).
    %% Soft check: every chunk has at least 1 token, no chunk is empty.
    lists:foreach(
      fun(C) ->
              ?assert(maps:get(token_count, C) >= 1)
      end,
      Chunks).

ids_deterministic_test() ->
    A = eval_chunker_struct:chunk(tiny_corpus(), opts(50)),
    B = eval_chunker_struct:chunk(tiny_corpus(), opts(50)),
    ?assertEqual([maps:get(chunk_id, C) || C <- A],
                 [maps:get(chunk_id, C) || C <- B]).
```

- [ ] **Step 2: Run tests — expect FAIL**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_chunker_struct_tests
```
Expected: `undefined function eval_chunker_struct:chunk/2`.

- [ ] **Step 3: Implement eval_chunker_struct**

`workbench/eval_track2/src/eval_chunker_struct.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Structure-aware Markdown chunker.
%%%
%%% Packs eval_md blocks into chunks bounded by `target_tokens`. Splits:
%%%   1. when the next block crosses a heading boundary at or shallower
%%%      than `split_on_depth` (default 2 = `##` sections), OR
%%%   2. when adding the next block would exceed the token budget.
%%%
%%% Paragraphs are atomic — never split inside a paragraph. Each chunk
%%% inherits the heading_path of its first block.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_chunker_struct).
-behaviour(eval_chunker).

-export([chunk/2]).

-spec chunk(binary(), map()) -> [eval_chunker:chunk()].
chunk(Markdown, Opts) ->
    Source = maps:get(source_file, Opts),
    TT = maps:get(target_tokens, Opts, 512),
    SD = maps:get(split_on_depth, Opts, 2),
    Blocks = eval_md:parse(Markdown),
    Groups = group(Blocks, TT, SD, []),
    Partials = [group_to_partial(Source, G) || G <- Groups, G =/= []],
    eval_chunker:normalize(struct, Partials).

%% Greedy grouping with token budget and heading-boundary split.
group([], _TT, _SD, Acc) ->
    lists:reverse(Acc);
group([B | Rest], TT, SD, []) ->
    group(Rest, TT, SD, [[B]]);
group([B | Rest], TT, SD, [Current | Older] = Acc) ->
    PrevPath = maps:get(heading_path, hd(Current)),
    NewPath = maps:get(heading_path, B),
    case split_here(PrevPath, NewPath, SD)
         orelse exceeds_budget(Current, B, TT) of
        true ->
            group(Rest, TT, SD, [[B], Current | Older]);
        false ->
            group(Rest, TT, SD, [[B | Current] | Older])
    end.

%% Split when the heading-path prefix up to depth SD changes.
split_here(PrevPath, NewPath, SD) ->
    prefix(PrevPath, SD) =/= prefix(NewPath, SD).

prefix(Path, SD) ->
    lists:sublist(Path, SD).

exceeds_budget(Current, B, TT) ->
    Sum = lists:sum([eval_tokens:count(maps:get(text, X)) || X <- Current]),
    NewT = eval_tokens:count(maps:get(text, B)),
    Sum + NewT > TT.

%% A group is reverse-chronological (head = last added); flip it for output.
group_to_partial(Source, Group) ->
    Ordered = lists:reverse(Group),
    First = hd(Ordered),
    Last = lists:last(Ordered),
    {Start, _} = maps:get(char_range, First),
    {_, End}   = maps:get(char_range, Last),
    Path = maps:get(heading_path, First),
    Text = iolist_to_binary(
             lists:join(<<"\n\n">>,
                        [maps:get(text, B) || B <- Ordered])),
    #{source_file => Source,
      heading_path => Path,
      char_range => {Start, End},
      text => Text}.
```

- [ ] **Step 4: Run tests — expect PASS**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_chunker_struct_tests
```
Expected: `All 5 tests passed.`

- [ ] **Step 5: Commit**

```bash
git add workbench/eval_track2/src/eval_chunker_struct.erl \
        workbench/eval_track2/test/eval_chunker_struct_tests.erl
git commit -m "eval_track2: structure-aware chunker (heading + budget)"
```

---

## Task 7: Corpus enumeration

**Files:**
- Create: `workbench/eval_track2/src/eval_corpus.erl`

Locates and reads the in-place corpus. Does NOT copy text into the repo.

- [ ] **Step 1: Implement eval_corpus**

`workbench/eval_track2/src/eval_corpus.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Corpus location + enumeration.
%%%
%%% Reads chapter Markdown files in place from the configured corpus
%%% directory. Returns {Filename, Bytes} pairs. Never copies or caches
%%% to disk (licensing — © O'Reilly 2016).
%%% @end
%%%-------------------------------------------------------------------
-module(eval_corpus).

-export([default_root/0, list/1, read_all/1]).

-spec default_root() -> binary().
default_root() ->
    Hoopdb = filename:absname("../../"),  %% from workbench/eval_track2
    iolist_to_binary(
      filename:join(Hoopdb, "priv/ai/erlang/sources/md/design-scale-erlang-otp")).

-spec list(binary()) -> [binary()].
list(Root) ->
    case file:list_dir(binary_to_list(Root)) of
        {ok, Files} ->
            Mds = [F || F <- Files, lists:suffix(".md", F)],
            Sorted = lists:sort(Mds),
            [iolist_to_binary(filename:join(Root, F)) || F <- Sorted];
        {error, Reason} ->
            error({corpus_root_unreadable, Root, Reason})
    end.

-spec read_all(binary()) -> [{binary(), binary()}].
read_all(Root) ->
    [begin
         {ok, B} = file:read_file(Path),
         {Path, B}
     end || Path <- list(Root)].
```

- [ ] **Step 2: Sanity-check it sees the corpus**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile && \
  erl -pa _build/default/lib/eval_track2/ebin -noshell -eval \
  "io:format(\"~p files~n\", [length(eval_corpus:list(eval_corpus:default_root()))]), halt()."
```
Expected: `16 files` (15 chapters + frontmatter).

- [ ] **Step 3: Commit**

```bash
git add workbench/eval_track2/src/eval_corpus.erl
git commit -m "eval_track2: corpus enumeration (read in place, never copied)"
```

---

## Task 8: Metrics module

**Files:**
- Create: `workbench/eval_track2/src/eval_metrics.erl`
- Test: `workbench/eval_track2/test/eval_metrics_tests.erl`

Graded relevance: relevant=2, partial=1, non-relevant=0. Mirrors the `barrel_vectordb_bm25_corpus_tests.erl` approach. Adds MRR.

- [ ] **Step 1: Write failing tests**

`workbench/eval_track2/test/eval_metrics_tests.erl`:
```erlang
-module(eval_metrics_tests).
-include_lib("eunit/include/eunit.hrl").

%% Results are [{ChunkId :: binary(), Score :: float()}].
%% Judgments are #{relevant := [ChunkId], partial := [ChunkId]}.

j(Rel, Part) -> #{relevant => Rel, partial => Part}.
r(Ids) -> [{Id, 1.0} || Id <- Ids].

precision_perfect_test() ->
    Results = r([<<"a">>, <<"b">>, <<"c">>]),
    J = j([<<"a">>, <<"b">>, <<"c">>], []),
    ?assertEqual(1.0, eval_metrics:precision_at_k(Results, J, 3)).

precision_none_test() ->
    Results = r([<<"x">>, <<"y">>]),
    J = j([<<"a">>], []),
    ?assertEqual(0.0, eval_metrics:precision_at_k(Results, J, 2)).

recall_perfect_test() ->
    Results = r([<<"a">>, <<"b">>]),
    J = j([<<"a">>, <<"b">>], []),
    ?assertEqual(1.0, eval_metrics:recall_at_k(Results, J, 5)).

recall_partial_test() ->
    Results = r([<<"a">>]),
    J = j([<<"a">>, <<"b">>], []),
    ?assertEqual(0.5, eval_metrics:recall_at_k(Results, J, 5)).

recall_no_relevant_test() ->
    %% Convention: no relevant docs => recall = 1.0 (matches BM25 corpus tests).
    Results = r([<<"a">>]),
    J = j([], []),
    ?assertEqual(1.0, eval_metrics:recall_at_k(Results, J, 5)).

ndcg_perfect_order_test() ->
    %% All relevant in top positions, in order -> 1.0.
    Results = r([<<"a">>, <<"b">>]),
    J = j([<<"a">>, <<"b">>], []),
    Got = eval_metrics:ndcg_at_k(Results, J, 5),
    ?assert(abs(Got - 1.0) < 0.0001).

ndcg_reversed_below_one_test() ->
    %% Same relevant set but with a non-relevant doc first -> < 1.0.
    Results = r([<<"x">>, <<"a">>, <<"b">>]),
    J = j([<<"a">>, <<"b">>], []),
    Got = eval_metrics:ndcg_at_k(Results, J, 5),
    ?assert(Got < 1.0),
    ?assert(Got > 0.0).

mrr_first_relevant_test() ->
    Results = r([<<"a">>, <<"b">>]),
    J = j([<<"a">>], []),
    ?assertEqual(1.0, eval_metrics:mrr(Results, J)).

mrr_third_relevant_test() ->
    Results = r([<<"x">>, <<"y">>, <<"a">>]),
    J = j([<<"a">>], []),
    Got = eval_metrics:mrr(Results, J),
    ?assert(abs(Got - 1.0 / 3.0) < 0.0001).

mrr_none_test() ->
    Results = r([<<"x">>, <<"y">>]),
    J = j([<<"a">>], []),
    ?assertEqual(0.0, eval_metrics:mrr(Results, J)).

aggregate_test() ->
    %% Mean across per-query scores.
    Per = [1.0, 0.5, 0.0],
    ?assertEqual(0.5, eval_metrics:mean(Per)),
    ?assertEqual(0.0, eval_metrics:mean([])).
```

- [ ] **Step 2: Run tests — expect FAIL**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_metrics_tests
```
Expected: `undefined function eval_metrics:precision_at_k/3`.

- [ ] **Step 3: Implement eval_metrics**

`workbench/eval_track2/src/eval_metrics.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc IR metrics for graded relevance judgments.
%%%
%%% Relevance grades:
%%%   relevant = 2
%%%   partial  = 1
%%%   other    = 0
%%%
%%% Metrics: P@K, R@K, nDCG@K, MRR, mean over per-query values.
%%% Convention: R@K with empty relevant set = 1.0 (matches the
%%% barrel_vectordb_bm25_corpus_tests baseline).
%%% @end
%%%-------------------------------------------------------------------
-module(eval_metrics).

-export([precision_at_k/3, recall_at_k/3, ndcg_at_k/3, mrr/2, mean/1]).

-type result()    :: {binary(), float()}.
-type judgments() :: #{relevant := [binary()], partial := [binary()]}.

-spec precision_at_k([result()], judgments(), pos_integer()) -> float().
precision_at_k(Results, J, K) ->
    TopIds = top_ids(Results, K),
    Rel = relevant_set(J),
    Hits = count_in(TopIds, Rel),
    Hits / K.

-spec recall_at_k([result()], judgments(), pos_integer()) -> float().
recall_at_k(Results, J, K) ->
    Rel = strict_relevant_set(J),
    case sets:size(Rel) of
        0 -> 1.0;
        N ->
            TopIds = top_ids(Results, K),
            Hits = count_in(TopIds, Rel),
            Hits / N
    end.

-spec ndcg_at_k([result()], judgments(), pos_integer()) -> float().
ndcg_at_k(Results, J, K) ->
    TopIds = top_ids(Results, K),
    Rel = strict_relevant_set(J),
    Part = partial_set(J),
    DCG = dcg(TopIds, Rel, Part),
    IDCG = ideal_dcg(sets:size(Rel), sets:size(Part), K),
    case IDCG of
        +0.0 -> 1.0;
        _    -> DCG / IDCG
    end.

-spec mrr([result()], judgments()) -> float().
mrr(Results, J) ->
    Rel = relevant_set(J),
    case first_hit(Results, Rel, 1) of
        none -> 0.0;
        Pos  -> 1.0 / Pos
    end.

-spec mean([float()]) -> float().
mean([])  -> 0.0;
mean(Xs)  -> lists:sum(Xs) / length(Xs).

%% ---------------- internals ----------------

top_ids(Results, K) ->
    [Id || {Id, _} <- lists:sublist(Results, K)].

relevant_set(#{relevant := R, partial := P}) ->
    sets:from_list(R ++ P).

strict_relevant_set(#{relevant := R}) ->
    sets:from_list(R).

partial_set(#{partial := P}) ->
    sets:from_list(P).

count_in(Ids, Set) ->
    lists:foldl(fun(Id, N) ->
                        case sets:is_element(Id, Set) of
                            true  -> N + 1;
                            false -> N
                        end
                end, 0, Ids).

dcg(Ids, Rel, Part) ->
    {Total, _} =
        lists:foldl(
          fun(Id, {Acc, Pos}) ->
                  Grade = grade(Id, Rel, Part),
                  Gain = Grade / math:log2(Pos + 1),
                  {Acc + Gain, Pos + 1}
          end,
          {0.0, 1},
          Ids),
    Total.

grade(Id, Rel, Part) ->
    case sets:is_element(Id, Rel) of
        true  -> 2.0;
        false ->
            case sets:is_element(Id, Part) of
                true  -> 1.0;
                false -> 0.0
            end
    end.

ideal_dcg(RelN, PartN, K) ->
    Grades = lists:duplicate(min(RelN, K), 2.0) ++
             lists:duplicate(min(PartN, max(0, K - RelN)), 1.0),
    Padded = lists:sublist(Grades ++ lists:duplicate(K, 0.0), K),
    {Total, _} =
        lists:foldl(
          fun(G, {Acc, Pos}) ->
                  {Acc + G / math:log2(Pos + 1), Pos + 1}
          end,
          {0.0, 1},
          Padded),
    Total.

first_hit([], _Rel, _Pos)              -> none;
first_hit([{Id, _} | T], Rel, Pos)     ->
    case sets:is_element(Id, Rel) of
        true  -> Pos;
        false -> first_hit(T, Rel, Pos + 1)
    end.
```

- [ ] **Step 4: Run tests — expect PASS**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_metrics_tests
```
Expected: `All 11 tests passed.`

- [ ] **Step 5: Commit**

```bash
git add workbench/eval_track2/src/eval_metrics.erl \
        workbench/eval_track2/test/eval_metrics_tests.erl
git commit -m "eval_track2: P@K, R@K, nDCG@K, MRR with graded relevance"
```

---

## Task 9: Judgments loader + query type

**Files:**
- Create: `workbench/eval_track2/src/eval_judgments.erl`
- Create: `workbench/eval_track2/priv/judgments/queries.template.terms`

Judgments file format (committed once locked):
```erlang
%% Format: [{QueryId :: binary(), Query :: binary(), Judgments}]
%%   Judgments = #{relevant => [chunk_id() :: binary()],
%%                 partial  => [chunk_id() :: binary()]}
%%
%% chunk_ids depend on the chunking strategy. The file therefore stores
%% judgments by *passage location* (source_file + heading_path key), and
%% the loader resolves to chunk_ids at load time given the chunker.
%%
%% Stored form per query:
%%   {QueryId, QueryText, #{relevant => [passage()], partial => [passage()]}}
%%   passage() :: #{source := binary(), heading_path := [binary()]}
```

This way, judgments are independent of chunking strategy — the same passage-level judgment translates into different chunk_ids per strategy at load time. This is essential for the chunking × retriever grid.

- [ ] **Step 1: Implement eval_judgments**

`workbench/eval_track2/src/eval_judgments.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Judgments loader.
%%%
%%% Judgments are authored at the PASSAGE level (source_file +
%%% heading_path), so the same hand-built relevance set translates
%%% across chunking strategies. At load time, given a strategy's
%%% chunks, each passage resolves to the set of chunk_ids whose
%%% (source_file, heading_path) matches.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_judgments).

-export([load/1, resolve/2]).

-export_type([passage/0, query/0, resolved_judgments/0]).

-type passage() :: #{source := binary(), heading_path := [binary()]}.

-type raw_judgments() :: #{relevant := [passage()],
                           partial  := [passage()]}.

-type query() :: #{id := binary(),
                   text := binary(),
                   judgments := raw_judgments()}.

-type resolved_judgments() :: #{relevant := [binary()],
                                partial  := [binary()]}.

-spec load(file:name_all()) -> [query()].
load(Path) ->
    {ok, [Terms]} = file:consult(Path),
    [#{id => Id, text => Text, judgments => J}
     || {Id, Text, J} <- Terms].

%% @doc Translate passage-level judgments into chunk_id sets, using a
%% list of chunks (typically for one strategy at a time).
-spec resolve(raw_judgments(), [eval_chunker:chunk()]) ->
    resolved_judgments().
resolve(#{relevant := R, partial := P}, Chunks) ->
    #{relevant => passages_to_ids(R, Chunks),
      partial  => passages_to_ids(P, Chunks)}.

passages_to_ids(Passages, Chunks) ->
    lists:flatten(
      [matching_ids(Pass, Chunks) || Pass <- Passages]).

matching_ids(#{source := S, heading_path := HP}, Chunks) ->
    [maps:get(chunk_id, C)
     || C <- Chunks,
        filename:basename(maps:get(source_file, C)) =:= S,
        prefix_matches(HP, maps:get(heading_path, C))].

%% A judgment's heading_path is matched as a *prefix* of a chunk's
%% heading_path: judging "Chapter 7 > Supervision Trees" matches chunks
%% nested at any depth under that section.
prefix_matches([], _)                      -> true;
prefix_matches(_, [])                      -> false;
prefix_matches([H | T1], [H | T2])         -> prefix_matches(T1, T2);
prefix_matches(_, _)                       -> false.
```

- [ ] **Step 2: Create the empty template**

`workbench/eval_track2/priv/judgments/queries.template.terms`:
```erlang
%% Track 2 query + judgment template — DO NOT score retrievers against
%% this file. Real judgments live in queries.terms (committed in Task 20).
%%
%% Format:
%%   [{QueryId :: binary(),
%%     QueryText :: binary(),
%%     #{relevant => [#{source := binary(), heading_path := [binary()]}],
%%       partial  => [#{source := binary(), heading_path := [binary()]}]}}]
%%
%% Passage-level: a judgment matches any chunk whose source_file ==
%% source AND whose heading_path starts with heading_path. This is
%% strategy-independent.

[
%% Example (delete and replace with real queries + judgments):
{<<"q01">>, <<"supervisor restart strategies">>,
 #{relevant => [#{source => <<"07-supervisors.md">>,
                  heading_path => [<<"Supervisors">>, <<"Supervision Trees">>]}],
   partial  => []}}
].
```

- [ ] **Step 3: Compile-only check**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile
```
Expected: clean compile.

- [ ] **Step 4: Commit**

```bash
git add workbench/eval_track2/src/eval_judgments.erl \
        workbench/eval_track2/priv/judgments/queries.template.terms
git commit -m "eval_track2: passage-level judgments loader + template

Judgments author at (source_file, heading_path) granularity so the same
relevance set translates across chunking strategies at load time."
```

---

## Task 10: BM25 retriever wrapper

**Files:**
- Create: `workbench/eval_track2/src/eval_bm25.erl`

- [ ] **Step 1: Implement eval_bm25**

`workbench/eval_track2/src/eval_bm25.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc BM25 retriever, wrapping the lifted barrel_vectordb_bm25.
%%%
%%% build/1 builds an index from a list of chunks; search/3 runs a
%%% query and returns [{ChunkId, Score}] sorted descending.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_bm25).

-export([build/1, search/3]).

-export_type([index/0]).

-opaque index() :: term().    %% barrel_vectordb_bm25:bm25_index()

-spec build([eval_chunker:chunk()]) -> index().
build(Chunks) ->
    Empty = barrel_vectordb_bm25:new(#{k1 => 1.2, b => 0.75}),
    lists:foldl(
      fun(#{chunk_id := Id, text := T}, Idx) ->
              barrel_vectordb_bm25:add(Idx, Id, T)
      end,
      Empty,
      Chunks).

-spec search(index(), binary(), pos_integer()) -> [{binary(), float()}].
search(Index, Query, K) ->
    barrel_vectordb_bm25:search(Index, Query, K).
```

- [ ] **Step 2: Compile-only check**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile
```
Expected: clean.

- [ ] **Step 3: Commit**

```bash
git add workbench/eval_track2/src/eval_bm25.erl
git commit -m "eval_track2: BM25 retriever wrapper around lifted barrel_vectordb_bm25"
```

---

## Task 11: Exact float32 vector retriever + fixtures loader

**Files:**
- Create: `workbench/eval_track2/src/eval_fixtures.erl`
- Create: `workbench/eval_track2/src/eval_vector.erl`
- Test: `workbench/eval_track2/test/eval_vector_tests.erl`

Fixture file format (see Conventions). Exact brute-force cosine over float32 vectors. Track 1 owns approximation; this track must be exact (CDC brief boundary).

- [ ] **Step 1: Implement eval_fixtures**

`workbench/eval_track2/src/eval_fixtures.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Embedding fixture file loader.
%%%
%%% On-disk format (gitignored; regenerated by priv/embed/embed.py):
%%%
%%%   <<NumVecs:32/big-unsigned, Dim:16/big-unsigned,
%%%     Entry:0/binary, ...>>
%%%
%%% Each entry:
%%%   <<IdLen:16/big-unsigned, Id:IdLen/binary,
%%%     Vec:(Dim*4)/binary>>     %% Dim float32-little values
%%% @end
%%%-------------------------------------------------------------------
-module(eval_fixtures).

-export([load/1]).

-export_type([fixtures/0]).

-type vector() :: [float()].
-type fixtures() :: #{dim := pos_integer(),
                      vectors := #{binary() => vector()}}.

-spec load(file:name_all()) -> fixtures().
load(Path) ->
    {ok, Bin} = file:read_file(Path),
    <<NumVecs:32/big-unsigned, Dim:16/big-unsigned, Rest/binary>> = Bin,
    Vectors = parse(Rest, Dim, NumVecs, #{}),
    #{dim => Dim, vectors => Vectors}.

parse(<<>>, _Dim, 0, Acc) ->
    Acc;
parse(Bin, Dim, Remaining, Acc) when Remaining > 0 ->
    <<IdLen:16/big-unsigned, Id:IdLen/binary,
      VecBin:(Dim*4)/binary, Rest/binary>> = Bin,
    Vec = unpack(VecBin, []),
    parse(Rest, Dim, Remaining - 1, Acc#{Id => Vec}).

unpack(<<>>, Acc) ->
    lists:reverse(Acc);
unpack(<<F:32/float-little, Rest/binary>>, Acc) ->
    unpack(Rest, [F | Acc]).
```

- [ ] **Step 2: Write failing vector tests**

`workbench/eval_track2/test/eval_vector_tests.erl`:
```erlang
-module(eval_vector_tests).
-include_lib("eunit/include/eunit.hrl").

%% Use small toy vectors. Cosine distance: identical -> 0; opposite -> 2; orthogonal -> 1.

fix() ->
    #{dim => 3,
      vectors => #{
        <<"a">> => [1.0, 0.0, 0.0],
        <<"b">> => [0.0, 1.0, 0.0],
        <<"c">> => [1.0, 1.0, 0.0]}}.

exact_match_first_test() ->
    Q = [1.0, 0.0, 0.0],
    Results = eval_vector:search(fix(), Q, 3),
    [{<<"a">>, _} | _] = Results.

returns_topk_test() ->
    Q = [1.0, 0.0, 0.0],
    R = eval_vector:search(fix(), Q, 2),
    ?assertEqual(2, length(R)).

higher_similarity_higher_score_test() ->
    Q = [1.0, 0.0, 0.0],
    %% Higher score = closer (we return similarity, not distance).
    [{Id1, S1}, {_Id2, S2} | _] = eval_vector:search(fix(), Q, 3),
    ?assertEqual(<<"a">>, Id1),
    ?assert(S1 >= S2).
```

- [ ] **Step 3: Run tests — expect FAIL**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_vector_tests
```
Expected: `undefined function eval_vector:search/3`.

- [ ] **Step 4: Implement eval_vector**

`workbench/eval_track2/src/eval_vector.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Exact float32 brute-force k-NN. Cosine similarity.
%%%
%%% Returns [{ChunkId, Similarity}] sorted by similarity descending,
%%% top K. Similarity = 1 - cosine_distance, so 1.0 = identical.
%%%
%%% This track measures the retrieval METHOD; HNSW approximation is
%%% Track 1's question. Brute-force keeps the comparison honest.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_vector).

-export([search/3]).

-spec search(eval_fixtures:fixtures(), [float()], pos_integer()) ->
    [{binary(), float()}].
search(#{vectors := V}, Query, K) ->
    QNorm = norm(Query),
    Scored =
        maps:fold(
          fun(Id, Vec, Acc) ->
                  Sim = cosine_sim(Query, QNorm, Vec),
                  [{Id, Sim} | Acc]
          end,
          [],
          V),
    Sorted = lists:sort(fun({_, A}, {_, B}) -> A > B end, Scored),
    lists:sublist(Sorted, K).

cosine_sim(Q, QNorm, V) ->
    Dot = dot(Q, V),
    VN = norm(V),
    case QNorm * VN of
        +0.0 -> 0.0;
        Denom -> Dot / Denom
    end.

dot(A, B) -> dot(A, B, 0.0).
dot([], [], Acc)             -> Acc;
dot([X | T1], [Y | T2], Acc) -> dot(T1, T2, Acc + X * Y).

norm(V) ->
    math:sqrt(lists:foldl(fun(X, A) -> A + X * X end, 0.0, V)).
```

- [ ] **Step 5: Run tests — expect PASS**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_vector_tests
```
Expected: `All 3 tests passed.`

- [ ] **Step 6: Commit**

```bash
git add workbench/eval_track2/src/eval_fixtures.erl \
        workbench/eval_track2/src/eval_vector.erl \
        workbench/eval_track2/test/eval_vector_tests.erl
git commit -m "eval_track2: exact float32 brute-force k-NN + fixtures loader

Cosine similarity, exhaustive scan. Track 1 owns HNSW approximation;
this track must measure the retrieval method, not the index."
```

---

## Task 12: Fusion (RRF + linear) with sweep parameters

**Files:**
- Create: `workbench/eval_track2/src/eval_fusion.erl`
- Test: `workbench/eval_track2/test/eval_fusion_tests.erl`

- [ ] **Step 1: Write failing tests**

`workbench/eval_track2/test/eval_fusion_tests.erl`:
```erlang
-module(eval_fusion_tests).
-include_lib("eunit/include/eunit.hrl").

r(L) -> [{Id, S} || {Id, S} <- L].

rrf_promotes_overlap_test() ->
    A = r([{<<"x">>, 0.9}, {<<"y">>, 0.5}, {<<"z">>, 0.1}]),
    B = r([{<<"y">>, 0.9}, {<<"w">>, 0.5}, {<<"x">>, 0.1}]),
    Fused = eval_fusion:rrf(A, B, 60, 10),
    %% y appears in both lists at top positions -> should rank first.
    [{<<"y">>, _} | _] = Fused.

linear_alpha_one_test() ->
    %% Alpha=1.0 -> only A's scores matter.
    A = r([{<<"x">>, 0.9}, {<<"y">>, 0.1}]),
    B = r([{<<"y">>, 0.9}, {<<"x">>, 0.1}]),
    [{Top, _} | _] = eval_fusion:linear(A, B, 1.0, 10),
    ?assertEqual(<<"x">>, Top).

linear_alpha_zero_test() ->
    %% Alpha=0.0 -> only B's scores matter.
    A = r([{<<"x">>, 0.9}, {<<"y">>, 0.1}]),
    B = r([{<<"y">>, 0.9}, {<<"x">>, 0.1}]),
    [{Top, _} | _] = eval_fusion:linear(A, B, 0.0, 10),
    ?assertEqual(<<"y">>, Top).

linear_caps_k_test() ->
    A = r([{<<"a">>, 1.0}, {<<"b">>, 0.5}]),
    B = r([{<<"c">>, 1.0}]),
    Fused = eval_fusion:linear(A, B, 0.5, 2),
    ?assertEqual(2, length(Fused)).

rrf_caps_k_test() ->
    A = r([{<<"a">>, 1.0}, {<<"b">>, 0.5}, {<<"c">>, 0.1}]),
    B = r([{<<"d">>, 0.9}]),
    Fused = eval_fusion:rrf(A, B, 60, 2),
    ?assertEqual(2, length(Fused)).

linear_handles_disjoint_test() ->
    %% Missing ids count as zero contribution from the other list.
    A = r([{<<"a">>, 1.0}]),
    B = r([{<<"b">>, 1.0}]),
    Fused = eval_fusion:linear(A, B, 0.5, 10),
    Ids = [Id || {Id, _} <- Fused],
    ?assert(lists:member(<<"a">>, Ids)),
    ?assert(lists:member(<<"b">>, Ids)).
```

- [ ] **Step 2: Run tests — expect FAIL**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_fusion_tests
```
Expected: `undefined function eval_fusion:rrf/4`.

- [ ] **Step 3: Implement eval_fusion**

`workbench/eval_track2/src/eval_fusion.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Result-list fusion: Reciprocal Rank Fusion + linear combination.
%%%
%%% Both fusions operate on two pre-sorted [{Id, Score}] result lists
%%% and return a top-K [{Id, FusedScore}] list.
%%%
%%% RRF (k typically 60):  score(d) = sum_l 1 / (k + rank_l(d))
%%% Linear (alpha in [0,1]): score(d) = alpha * norm(A)(d)
%%%                                   + (1-alpha) * norm(B)(d)
%%%   with min-max normalization per source list (BM25 and cosine
%%%   produce very different score scales).
%%% @end
%%%-------------------------------------------------------------------
-module(eval_fusion).

-export([rrf/4, linear/4]).

-type result() :: {binary(), float()}.

-spec rrf([result()], [result()], pos_integer(), pos_integer()) ->
    [result()].
rrf(A, B, K, TopK) ->
    Ranks = merge_ranks(rank_map(A), rank_map(B)),
    Scored = maps:fold(
               fun(Id, {RankA, RankB}, Acc) ->
                       Score = contrib(RankA, K) + contrib(RankB, K),
                       [{Id, Score} | Acc]
               end,
               [],
               Ranks),
    take_top(Scored, TopK).

-spec linear([result()], [result()], float(), pos_integer()) ->
    [result()].
linear(A, B, Alpha, TopK) ->
    NA = normalize(A),
    NB = normalize(B),
    Combined = merge_scores(NA, NB),
    Scored = maps:fold(
               fun(Id, {SA, SB}, Acc) ->
                       Score = Alpha * SA + (1.0 - Alpha) * SB,
                       [{Id, Score} | Acc]
               end,
               [],
               Combined),
    take_top(Scored, TopK).

%% ---------------- internals ----------------

rank_map(Results) ->
    {Map, _} =
        lists:foldl(
          fun({Id, _}, {M, R}) ->
                  {M#{Id => R}, R + 1}
          end,
          {#{}, 1},
          Results),
    Map.

merge_ranks(MA, MB) ->
    AllIds = lists:usort(maps:keys(MA) ++ maps:keys(MB)),
    lists:foldl(
      fun(Id, Acc) ->
              Acc#{Id => {maps:get(Id, MA, undefined),
                          maps:get(Id, MB, undefined)}}
      end,
      #{},
      AllIds).

contrib(undefined, _K) -> 0.0;
contrib(Rank, K)       -> 1.0 / (K + Rank).

%% Min-max normalize a [{Id, Score}] list to [0,1].
normalize([]) -> #{};
normalize(Results) ->
    Scores = [S || {_, S} <- Results],
    Min = lists:min(Scores),
    Max = lists:max(Scores),
    Range = Max - Min,
    maps:from_list(
      [{Id,
        case Range of
            +0.0 -> 1.0;
            _    -> (S - Min) / Range
        end}
       || {Id, S} <- Results]).

merge_scores(MA, MB) ->
    AllIds = lists:usort(maps:keys(MA) ++ maps:keys(MB)),
    lists:foldl(
      fun(Id, Acc) ->
              Acc#{Id => {maps:get(Id, MA, 0.0),
                          maps:get(Id, MB, 0.0)}}
      end,
      #{},
      AllIds).

take_top(Scored, K) ->
    Sorted = lists:sort(fun({_, A}, {_, B}) -> A > B end, Scored),
    lists:sublist(Sorted, K).
```

- [ ] **Step 4: Run tests — expect PASS**

Run:
```bash
cd workbench/eval_track2 && rebar3 eunit --module=eval_fusion_tests
```
Expected: `All 6 tests passed.`

- [ ] **Step 5: Commit**

```bash
git add workbench/eval_track2/src/eval_fusion.erl \
        workbench/eval_track2/test/eval_fusion_tests.erl
git commit -m "eval_track2: RRF + min-max-normalized linear fusion"
```

---

## Task 13: Chunk dumper for the Python regenerate step

**Files:**
- Create: `workbench/eval_track2/src/eval_dump.erl`

Writes `{chunk_id, text}` records to `_chunks/<strategy>.bin` for the Python embedder. Also dumps queries to `_chunks/queries.bin` (queries are embedded too, since the runner needs query vectors). Format is the same packed binary as fixtures, minus the float payload:

```
<<NumItems:32/big-unsigned,
  <<IdLen:16/big, Id:IdLen/binary,
    TextLen:32/big, Text:TextLen/binary>> ...>>
```

- [ ] **Step 1: Implement eval_dump**

`workbench/eval_track2/src/eval_dump.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Dump chunks and queries to packed binaries for the Python
%%% embedder. Output dir is gitignored (`_chunks/`).
%%% @end
%%%-------------------------------------------------------------------
-module(eval_dump).

-export([dump_all/0, dump_chunks/2, dump_queries/2]).

-define(CHUNKS_DIR, "_chunks").

-spec dump_all() -> ok.
dump_all() ->
    ok = filelib:ensure_dir(?CHUNKS_DIR ++ "/x"),
    Root = eval_corpus:default_root(),
    Corpus = eval_corpus:read_all(Root),
    Strategies = [{fixed,
                   fun(Text, Src) ->
                       eval_chunker_fixed:chunk(Text,
                         #{source_file => Src,
                           window_tokens => 512,
                           overlap_tokens => 64})
                   end},
                  {struct,
                   fun(Text, Src) ->
                       eval_chunker_struct:chunk(Text,
                         #{source_file => Src,
                           target_tokens => 512,
                           split_on_depth => 2})
                   end}],
    lists:foreach(
      fun({Name, Fn}) ->
              Chunks = lists:flatmap(
                         fun({Src, Body}) -> Fn(Body, Src) end,
                         Corpus),
              Path = filename:join(?CHUNKS_DIR,
                                   atom_to_list(Name) ++ ".bin"),
              dump_chunks(Path, Chunks),
              io:format("dumped ~p ~p chunks -> ~s~n",
                        [length(Chunks), Name, Path])
      end,
      Strategies),

    %% Queries
    Queries = eval_judgments:load("priv/judgments/queries.terms"),
    QPath = filename:join(?CHUNKS_DIR, "queries.bin"),
    dump_queries(QPath, Queries),
    io:format("dumped ~p queries -> ~s~n", [length(Queries), QPath]),
    ok.

-spec dump_chunks(file:name_all(), [eval_chunker:chunk()]) -> ok.
dump_chunks(Path, Chunks) ->
    N = length(Chunks),
    Items =
        [<<(byte_size(maps:get(chunk_id, C))):16/big,
           (maps:get(chunk_id, C))/binary,
           (byte_size(maps:get(text, C))):32/big,
           (maps:get(text, C))/binary>>
         || C <- Chunks],
    file:write_file(Path,
                    iolist_to_binary([<<N:32/big>>, Items])).

-spec dump_queries(file:name_all(), [eval_judgments:query()]) -> ok.
dump_queries(Path, Queries) ->
    N = length(Queries),
    Items =
        [<<(byte_size(Id)):16/big, Id/binary,
           (byte_size(Text)):32/big, Text/binary>>
         || #{id := Id, text := Text} <- Queries],
    file:write_file(Path,
                    iolist_to_binary([<<N:32/big>>, Items])).
```

- [ ] **Step 2: Compile**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile
```
Expected: clean.

- [ ] **Step 3: Commit**

```bash
git add workbench/eval_track2/src/eval_dump.erl
git commit -m "eval_track2: dump chunks + queries to packed binaries for embedder"
```

---

## Task 14: Python embedding regenerate step

**Files:**
- Create: `workbench/eval_track2/priv/embed/requirements.txt`
- Create: `workbench/eval_track2/priv/embed/embed.py`
- Create: `workbench/eval_track2/priv/embed/README.md`

Model pin: `sentence-transformers/all-mpnet-base-v2` (768-dim, well-suited for technical English). Version pin via exact package versions; the model itself is pinned by HF revision hash recorded in README.

- [ ] **Step 1: Pin requirements**

`workbench/eval_track2/priv/embed/requirements.txt`:
```
sentence-transformers==3.0.1
torch==2.3.1
transformers==4.41.2
numpy==1.26.4
```

- [ ] **Step 2: Write embed.py**

`workbench/eval_track2/priv/embed/embed.py`:
```python
#!/usr/bin/env python3
"""Offline embedding step for hoopdb Track 2.

Reads a packed binary of {id, text} records from --input and writes a
packed binary of {id, float32 vector} to --output. The model and
revision are pinned below; if you change them, also bump the README
and re-run end-to-end.

Format (input):
  uint32 big-endian count
  repeated:
    uint16 big-endian id_len, bytes id,
    uint32 big-endian text_len, bytes text (UTF-8)

Format (output):
  uint32 big-endian count
  uint16 big-endian dim
  repeated:
    uint16 big-endian id_len, bytes id,
    dim * float32 little-endian
"""

import argparse
import struct
import sys

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION = "bd44305fd6a1b43c16baf96765e2ecb20bca8e1d"  # pinned; verify in README


def read_items(path):
    with open(path, "rb") as f:
        data = f.read()
    off = 0
    (count,) = struct.unpack_from(">I", data, off)
    off += 4
    items = []
    for _ in range(count):
        (id_len,) = struct.unpack_from(">H", data, off)
        off += 2
        ident = data[off:off + id_len]
        off += id_len
        (text_len,) = struct.unpack_from(">I", data, off)
        off += 4
        text = data[off:off + text_len].decode("utf-8")
        off += text_len
        items.append((ident, text))
    return items


def write_vectors(path, dim, items_and_vecs):
    with open(path, "wb") as f:
        f.write(struct.pack(">I", len(items_and_vecs)))
        f.write(struct.pack(">H", dim))
        for ident, vec in items_and_vecs:
            f.write(struct.pack(">H", len(ident)))
            f.write(ident)
            for x in vec:
                f.write(struct.pack("<f", float(x)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    print(f"loading model {MODEL_NAME} @ {MODEL_REVISION}", file=sys.stderr)
    model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)
    dim = model.get_sentence_embedding_dimension()

    items = read_items(args.input)
    print(f"embedding {len(items)} items (dim={dim})", file=sys.stderr)

    texts = [t for (_, t) in items]
    vectors = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=False,
        convert_to_numpy=True,
    )

    out = list(zip([i for (i, _) in items], vectors))
    write_vectors(args.output, dim, out)
    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Embed README**

`workbench/eval_track2/priv/embed/README.md`:
```markdown
# Offline embedding instrument (NOT shipped)

This is a **build-time tool** for Track 2, not part of hoopdb. It exists
only to produce embedding fixtures for the eval. Hoopdb's runtime is pure
Erlang; Python never appears there.

## Model

- **Name:** `sentence-transformers/all-mpnet-base-v2`
- **Revision pin:** `bd44305fd6a1b43c16baf96765e2ecb20bca8e1d`
- **Dim:** 768

Verify the revision:
```bash
python3 -c "from huggingface_hub import HfApi; \
print(HfApi().model_info('sentence-transformers/all-mpnet-base-v2', \
revision='bd44305fd6a1b43c16baf96765e2ecb20bca8e1d').sha)"
```

If the revision drift, **stop** and update both this README and `embed.py`
together, then re-embed everything.

## Use

Invoked by `bin/regenerate-embeddings.sh`. Do not call directly unless
debugging.

## Licensing

Embeddings are derived from copyrighted material (© O'Reilly 2016). They
are **gitignored** (see `.gitignore`). Reproducibility comes from this
script + the model pin + the in-place corpus, not from redistributing the
fixtures.
```

- [ ] **Step 4: Commit**

```bash
git add workbench/eval_track2/priv/embed/requirements.txt \
        workbench/eval_track2/priv/embed/embed.py \
        workbench/eval_track2/priv/embed/README.md
git commit -m "eval_track2: pinned-model Python embedder (offline instrument only)

Pinned all-mpnet-base-v2 at a specific HF revision. Fixtures gitignored
(corpus is copyrighted); reproducibility = script + model pin + corpus."
```

---

## Task 15: Bash entrypoints

**Files:**
- Create: `workbench/eval_track2/bin/regenerate-embeddings.sh`
- Create: `workbench/eval_track2/bin/run-eval.sh`

- [ ] **Step 1: regenerate-embeddings.sh**

`workbench/eval_track2/bin/regenerate-embeddings.sh`:
```bash
#!/usr/bin/env bash
# Regenerate embedding fixtures from the in-place corpus.
# Output: _fixtures/{fixed,struct,queries}.bin   (gitignored)
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p _chunks _fixtures

# 1. Build + dump chunks (and queries) from Erlang.
rebar3 compile
erl -pa _build/default/lib/eval_track2/ebin \
    _build/default/lib/eval_track2/ebin \
  -noshell -eval "eval_dump:dump_all(), halt()."

# 2. Set up Python env (idempotent).
if [ ! -d priv/embed/.venv ]; then
    python3 -m venv priv/embed/.venv
fi
# shellcheck disable=SC1091
source priv/embed/.venv/bin/activate
pip install --quiet -r priv/embed/requirements.txt

# 3. Embed each strategy + queries.
for name in fixed struct queries; do
    python3 priv/embed/embed.py \
        --input "_chunks/${name}.bin" \
        --output "_fixtures/${name}.bin"
done

echo "OK: fixtures in _fixtures/"
```

- [ ] **Step 2: run-eval.sh**

`workbench/eval_track2/bin/run-eval.sh`:
```bash
#!/usr/bin/env bash
# Run the eval grid. Requires _fixtures/ from regenerate-embeddings.sh
# and a committed priv/judgments/queries.terms.
set -euo pipefail
cd "$(dirname "$0")/.."

# Pre-flight.
for f in priv/judgments/queries.terms \
         _fixtures/fixed.bin \
         _fixtures/struct.bin \
         _fixtures/queries.bin; do
    if [ ! -f "$f" ]; then
        echo "FATAL: missing $f" >&2
        if [[ "$f" == _fixtures/* ]]; then
            echo "  run bin/regenerate-embeddings.sh first" >&2
        else
            echo "  judgments must be locked before running the eval" >&2
        fi
        exit 2
    fi
done

mkdir -p results
rebar3 compile
erl -pa _build/default/lib/eval_track2/ebin \
  -noshell -eval "eval_runner:run(), halt()."

echo "OK: results in results/"
```

- [ ] **Step 3: chmod +x**

Run:
```bash
chmod +x workbench/eval_track2/bin/regenerate-embeddings.sh \
         workbench/eval_track2/bin/run-eval.sh
```

- [ ] **Step 4: Commit**

```bash
git add workbench/eval_track2/bin/regenerate-embeddings.sh \
        workbench/eval_track2/bin/run-eval.sh
git commit -m "eval_track2: one-command runner + regenerate scripts"
```

---

## Task 16: Runner — the grid

**Files:**
- Create: `workbench/eval_track2/src/eval_runner.erl`

Executes the full chunking × retriever × fusion grid, computes per-query and aggregate metrics, hands results off to `eval_report`.

- [ ] **Step 1: Implement eval_runner**

`workbench/eval_track2/src/eval_runner.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc One-command eval runner.
%%%
%%% For each (strategy, retriever, query) cell, retrieves K=20 results
%%% and scores P@5, P@10, R@10, nDCG@10, MRR against passage-level
%%% judgments resolved into chunk-ids for that strategy. Writes
%%% results/grid.terms (machine) + results/report.md (human).
%%% @end
%%%-------------------------------------------------------------------
-module(eval_runner).

-export([run/0]).

-define(K_INTERNAL,   20).
-define(JUDGMENTS,    "priv/judgments/queries.terms").
-define(FIXTURE_DIR,  "_fixtures").
-define(RESULTS_DIR,  "results").

run() ->
    Corpus = eval_corpus:read_all(eval_corpus:default_root()),
    Queries = eval_judgments:load(?JUDGMENTS),
    QueryFix = eval_fixtures:load(filename:join(?FIXTURE_DIR, "queries.bin")),
    Strategies = [{fixed, fixed_opts()}, {struct, struct_opts()}],
    Grid = run_strategies(Strategies, Corpus, Queries, QueryFix),
    ok = eval_report:write(?RESULTS_DIR, Grid).

fixed_opts()  -> #{window_tokens => 512, overlap_tokens => 64}.
struct_opts() -> #{target_tokens => 512, split_on_depth => 2}.

run_strategies(Strategies, Corpus, Queries, QueryFix) ->
    [run_strategy(Name, Opts, Corpus, Queries, QueryFix)
     || {Name, Opts} <- Strategies].

run_strategy(Name, Opts, Corpus, Queries, QueryFix) ->
    Chunks = chunks_for(Name, Opts, Corpus),
    BM25Idx = eval_bm25:build(Chunks),
    VecFix = eval_fixtures:load(
               filename:join(?FIXTURE_DIR, atom_to_list(Name) ++ ".bin")),
    Retrievers = retrievers(BM25Idx, VecFix, QueryFix),
    PerRetriever =
        [{R, run_retriever(R, Fn, Chunks, Queries)}
         || {R, Fn} <- Retrievers],
    #{strategy => Name, chunk_count => length(Chunks),
      retrievers => PerRetriever}.

chunks_for(fixed, Opts, Corpus) ->
    lists:flatmap(
      fun({Src, Body}) ->
              eval_chunker_fixed:chunk(Body, Opts#{source_file => Src})
      end,
      Corpus);
chunks_for(struct, Opts, Corpus) ->
    lists:flatmap(
      fun({Src, Body}) ->
              eval_chunker_struct:chunk(Body, Opts#{source_file => Src})
      end,
      Corpus).

retrievers(BM25Idx, VecFix, QueryFix) ->
    BM25 = fun(Q) -> eval_bm25:search(BM25Idx, query_text(Q), ?K_INTERNAL) end,
    Vec  = fun(Q) ->
                   QVec = query_vector(Q, QueryFix),
                   eval_vector:search(VecFix, QVec, ?K_INTERNAL)
           end,
    Hybrid =
        [fusion_retriever(BM25, Vec, R)
         || R <- fusion_grid()],
    [{bm25, BM25}, {vector, Vec} | Hybrid].

fusion_grid() ->
    [{rrf, 30}, {rrf, 60}, {rrf, 90},
     {linear, 0.0}, {linear, 0.25}, {linear, 0.5},
     {linear, 0.75}, {linear, 1.0}].

fusion_retriever(BM25, Vec, {rrf, K} = R) ->
    {R, fun(Q) -> eval_fusion:rrf(BM25(Q), Vec(Q), K, ?K_INTERNAL) end};
fusion_retriever(BM25, Vec, {linear, Alpha} = R) ->
    {R, fun(Q) -> eval_fusion:linear(BM25(Q), Vec(Q), Alpha, ?K_INTERNAL) end}.

run_retriever(_R, Fn, Chunks, Queries) ->
    PerQuery =
        [begin
             Results = Fn(Q),
             Resolved = eval_judgments:resolve(
                          maps:get(judgments, Q), Chunks),
             #{query_id => maps:get(id, Q),
               p_at_5  => eval_metrics:precision_at_k(Results, Resolved, 5),
               p_at_10 => eval_metrics:precision_at_k(Results, Resolved, 10),
               r_at_10 => eval_metrics:recall_at_k(Results, Resolved, 10),
               ndcg_10 => eval_metrics:ndcg_at_k(Results, Resolved, 10),
               mrr     => eval_metrics:mrr(Results, Resolved)}
         end
         || Q <- Queries],
    aggregate(PerQuery).

aggregate(PerQuery) ->
    Metric = fun(K) -> eval_metrics:mean([maps:get(K, P) || P <- PerQuery]) end,
    #{per_query => PerQuery,
      mean => #{p_at_5  => Metric(p_at_5),
                p_at_10 => Metric(p_at_10),
                r_at_10 => Metric(r_at_10),
                ndcg_10 => Metric(ndcg_10),
                mrr     => Metric(mrr)}}.

query_text(#{text := T}) -> T.

query_vector(#{id := Id}, #{vectors := V}) ->
    case maps:find(Id, V) of
        {ok, Vec} -> Vec;
        error     -> error({missing_query_embedding, Id})
    end.
```

- [ ] **Step 2: Compile-only check**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile
```
Expected: clean (eval_report doesn't exist yet → warnings_as_errors will fail on the undefined call). If it fails, that's expected — proceed to Task 17 immediately, then re-check.

If `rebar3 xref` flags `eval_report:write/2` as undefined, that's the same expected gap; addressed in Task 17.

- [ ] **Step 3: Commit**

```bash
git add workbench/eval_track2/src/eval_runner.erl
git commit -m "eval_track2: full chunking × retriever × fusion grid runner"
```

---

## Task 17: Report writer

**Files:**
- Create: `workbench/eval_track2/src/eval_report.erl`

Writes a machine-readable `grid.terms` and a human-readable `report.md` with the grid table + caveats.

- [ ] **Step 1: Implement eval_report**

`workbench/eval_track2/src/eval_report.erl`:
```erlang
%%%-------------------------------------------------------------------
%%% @doc Write eval results in both machine- and human-readable form.
%%% @end
%%%-------------------------------------------------------------------
-module(eval_report).

-export([write/2]).

-spec write(file:name_all(), [map()]) -> ok.
write(Dir, Grid) ->
    ok = filelib:ensure_dir(filename:join(Dir, "x")),
    write_terms(filename:join(Dir, "grid.terms"), Grid),
    write_markdown(filename:join(Dir, "report.md"), Grid),
    ok.

write_terms(Path, Grid) ->
    Bin = iolist_to_binary(io_lib:format("~p.~n", [Grid])),
    file:write_file(Path, Bin).

write_markdown(Path, Grid) ->
    IO = [header(), grid_tables(Grid), caveats()],
    file:write_file(Path, iolist_to_binary(IO)).

header() ->
    [<<"# Track 2 — Retrieval Quality Eval Results\n\n">>,
     <<"Corpus: Cesarini & Vinoski, *Designing for Scalability with Erlang/OTP* ">>,
     <<"(O'Reilly, 2016; © all rights reserved; read in place).\n\n">>,
     <<"Embedding model: sentence-transformers/all-mpnet-base-v2 (768-dim).\n\n">>,
     <<"Metrics: P@5, P@10, R@10, nDCG@10, MRR. Internal K=20.\n\n">>].

grid_tables(Grid) ->
    [strategy_table(S) || S <- Grid].

strategy_table(#{strategy := Strat, chunk_count := N,
                 retrievers := Per}) ->
    [io_lib:format("## Strategy: ~p  (chunks: ~p)~n~n", [Strat, N]),
     <<"| Retriever | P@5 | P@10 | R@10 | nDCG@10 | MRR |\n">>,
     <<"|-----------|----:|-----:|-----:|--------:|----:|\n">>,
     [row(R, M) || {R, #{mean := M}} <- Per],
     <<"\n">>].

row(R, M) ->
    io_lib:format("| ~s | ~.3f | ~.3f | ~.3f | ~.3f | ~.3f |~n",
                  [retriever_name(R),
                   maps:get(p_at_5, M),
                   maps:get(p_at_10, M),
                   maps:get(r_at_10, M),
                   maps:get(ndcg_10, M),
                   maps:get(mrr, M)]).

retriever_name(bm25)              -> "BM25";
retriever_name(vector)            -> "vector (exact)";
retriever_name({rrf, K})          -> io_lib:format("RRF k=~p", [K]);
retriever_name({linear, A})       -> io_lib:format("linear α=~.2f", [A]).

caveats() ->
    [<<"\n## Caveats\n\n">>,
     <<"- **Small-corpus noise.** A few dozen queries over a few thousand ">>,
     <<"chunks produces wide CIs; treat absolute 'which retriever wins' as ">>,
     <<"directional. The chunking comparison is more robust than absolute ">>,
     <<"quality scores.\n">>,
     <<"- **Vector arm is exact.** Brute-force float32 k-NN; no HNSW ">>,
     <<"approximation in play (that's Track 1's question).\n">>,
     <<"- **Judgments pre-registered** before retrievers were tuned (Boundary 4).\n">>,
     <<"- **Per-query results** are in `grid.terms`.\n">>].
```

- [ ] **Step 2: Compile end-to-end**

Run:
```bash
cd workbench/eval_track2 && rebar3 compile && rebar3 xref
```
Expected: clean compile, clean xref.

- [ ] **Step 3: Commit**

```bash
git add workbench/eval_track2/src/eval_report.erl
git commit -m "eval_track2: grid.terms (machine) + report.md (human) writer"
```

---

## Task 18: Dry-run with synthetic judgments

**Files:**
- Temp: `workbench/eval_track2/priv/judgments/queries.terms` (synthetic, replaced in Task 20)

Smoke-test the full pipeline against a hand-crafted *tiny* judgment file pointing at known passages, with synthetic embedding fixtures (small fake vectors). Confirms the pipeline runs end-to-end before Duncan invests time in real judging.

- [ ] **Step 1: Write a 3-query synthetic judgments file**

`workbench/eval_track2/priv/judgments/queries.terms`:
```erlang
%% SYNTHETIC dry-run judgments — REPLACE in Task 20 before any real run.
[
{<<"q01">>, <<"supervisor restart strategy">>,
 #{relevant => [#{source => <<"07-supervisors.md">>,
                  heading_path => [<<"Supervisors">>]}],
   partial  => []}},
{<<"q02">>, <<"gen_server callback">>,
 #{relevant => [#{source => <<"03-generic-servers.md">>,
                  heading_path => []}],
   partial  => []}},
{<<"q03">>, <<"distributed erlang nodes">>,
 #{relevant => [#{source => <<"12-distributed-architectures.md">>,
                  heading_path => []}],
   partial  => []}}
].
```

- [ ] **Step 2: Generate synthetic fixtures (skip Python — write Erlang stubs)**

Use a one-off shell snippet to write tiny synthetic fixtures so the dry-run doesn't depend on the Python step. Random 16-dim vectors per chunk_id.

Run:
```bash
cd workbench/eval_track2 && rebar3 compile && \
mkdir -p _chunks _fixtures && \
erl -pa _build/default/lib/eval_track2/ebin -noshell -eval '
  Corpus = eval_corpus:read_all(eval_corpus:default_root()),
  Make = fun(Strategy, Opts, Fn) ->
    Chunks = lists:flatmap(
               fun({Src, Body}) -> Fn(Body, Opts#{source_file => Src}) end,
               Corpus),
    rand:seed(exsss, {1,2,3}),
    Items = [{maps:get(chunk_id, C),
              [rand:uniform_real() || _ <- lists:seq(1, 16)]} || C <- Chunks],
    Bin = iolist_to_binary(
            [<<(length(Items)):32/big, 16:16/big>>,
             [<<(byte_size(I)):16/big, I/binary,
                << <<X:32/float-little>> || X <- V >>/binary >>
              || {I, V} <- Items]]),
    file:write_file("_fixtures/" ++ atom_to_list(Strategy) ++ ".bin", Bin)
  end,
  Make(fixed, #{window_tokens => 512, overlap_tokens => 64},
       fun eval_chunker_fixed:chunk/2),
  Make(struct, #{target_tokens => 512, split_on_depth => 2},
       fun eval_chunker_struct:chunk/2),
  %% queries
  Queries = eval_judgments:load("priv/judgments/queries.terms"),
  rand:seed(exsss, {4,5,6}),
  QItems = [{maps:get(id, Q),
             [rand:uniform_real() || _ <- lists:seq(1, 16)]} || Q <- Queries],
  QBin = iolist_to_binary(
           [<<(length(QItems)):32/big, 16:16/big>>,
            [<<(byte_size(I)):16/big, I/binary,
               << <<X:32/float-little>> || X <- V >>/binary >>
             || {I, V} <- QItems]]),
  file:write_file("_fixtures/queries.bin", QBin),
  io:format("synthetic fixtures written~n"),
  halt().'
```

Expected: `synthetic fixtures written`.

- [ ] **Step 3: Run the harness end-to-end**

Run:
```bash
cd workbench/eval_track2 && bin/run-eval.sh
```
Expected: prints `OK: results in results/`. `results/grid.terms` and `results/report.md` are populated. The metric numbers don't matter — what matters is that *nothing crashed* and the report has the expected table shape (2 strategies × 10 retriever rows each).

- [ ] **Step 4: Inspect the report**

Run:
```bash
cat workbench/eval_track2/results/report.md
```
Expected: two strategy tables (`fixed`, `struct`) each with rows for BM25, vector (exact), three RRF k variants, five linear α variants. Numbers may be near-random because fixtures are synthetic — that is fine.

- [ ] **Step 5: Clean dry-run artifacts (they're gitignored, but tidy)**

Run:
```bash
rm -rf workbench/eval_track2/_chunks \
       workbench/eval_track2/_fixtures \
       workbench/eval_track2/results
```

- [ ] **Step 6: NO commit yet**

The synthetic `queries.terms` is a placeholder; it'll be replaced in Task 20. Leave it uncommitted (or git-stash it) and announce: "dry-run green; pipeline shape confirmed."

---

## Task 19: Query-set authoring (handoff to Duncan)

**Files:**
- Modify: `workbench/eval_track2/priv/judgments/queries.template.terms` (add categories + guidance)
- Create: `workbench/eval_track2/priv/judgments/AUTHORING.md`

This is the **manual labor handoff**. CC drafts the query set and judging instructions; Duncan does the judging. After Duncan finishes, Task 20 commits the result.

- [ ] **Step 1: Expand the template with category-balanced query slots**

`workbench/eval_track2/priv/judgments/queries.template.terms`:
```erlang
%% Track 2 query template — Duncan fills these in, then we commit as
%% queries.terms (Task 20). DO NOT score retrievers against this file.
%%
%% Target: 25–30 queries balanced across five categories.
%%   1. Single-term (5 queries): one BM25 keyword that should match well
%%   2. Multi-term phrases (5 queries): require both terms for top rank
%%   3. Conceptual / paraphrase (8 queries): wording differs from the
%%      passage — vector should help here; BM25 may struggle
%%   4. Rare-term / OTP-specific (5 queries): high-IDF, deep-knowledge
%%   5. Common / generic (5 queries): low-IDF, tests result ordering
%%
%% For each query, list passages that should be top-K:
%%   - relevant: directly answers the query (grade 2)
%%   - partial: related/useful but not the best answer (grade 1)
%%
%% Passage granularity: (source, heading_path). The judgment resolves
%% to all chunks whose source matches and whose heading_path is prefixed
%% by the judgment's heading_path. Leaving heading_path = [] matches
%% any chunk in that file.

[
%% --- Single-term ---
%% {<<"q01">>, <<"...">>, #{relevant => [...], partial => [...]}},

%% --- Multi-term ---

%% --- Conceptual ---

%% --- Rare-term ---

%% --- Common ---
].
```

- [ ] **Step 2: Write the authoring guide**

`workbench/eval_track2/priv/judgments/AUTHORING.md`:
```markdown
# Judgment Authoring

**Read once before judging.** This is Boundary 4 from the CDC brief:
judgments lock *before* any retriever is tuned against them. After
`queries.terms` is committed in Task 20, no edits.

## The corpus

`priv/ai/erlang/sources/md/design-scale-erlang-otp/*.md` — 15 chapters
of Cesarini & Vinoski, plus frontmatter. Browse it; the queries should
reflect what a real reader would actually ask.

## Process

1. **Draft 25–30 queries**, balanced across the five categories in the
   template. Write the query the way a reader would type it.
2. **For each query, identify relevant passages BLIND.** Do NOT run any
   retriever first. Open the chapter files directly, find the passage(s)
   that answer the query, and record `(source, heading_path)` for each.
   - `relevant` = directly answers (grade 2)
   - `partial`  = useful context but not the answer (grade 1)
3. **Heading_path matches by prefix.** Listing
   `[<<"Supervisors">>, <<"Supervision Trees">>]` matches any chunk
   under that subsection. Listing `[]` matches any chunk in the file.
   Be as specific as the smallest passage you'd actually point a reader
   to. Don't be vague to "cover yourself."
4. **Aim for 1–4 relevant passages per query.** Too many = the query is
   too generic; too few = the query is too specific.
5. **Commit the file once done**; this is Task 20 in the plan.

## What "blind judging" means

You may NOT look at any retriever's output before recording judgments.
If you've already seen results (e.g. from the dry-run), pick a different
query for that slot. The whole eval is invalid if judgments are
back-fitted to retriever output.

## Sanity check before commit

- 25–30 queries total
- Roughly balanced across the five categories
- Every query has ≥1 entry in `relevant`
- Spot-check 3 random queries: open the chapter and verify the passage
  actually answers the query

If unsure about a query, drop it. A smaller, honest judgment set beats
a larger, contaminated one.
```

- [ ] **Step 3: Commit the authoring scaffolding**

```bash
git add workbench/eval_track2/priv/judgments/queries.template.terms \
        workbench/eval_track2/priv/judgments/AUTHORING.md
git commit -m "eval_track2: judgment authoring template + blind-judging guide

Duncan's authoring step. Boundary 4: judgments lock before any retriever
output is scored against them."
```

- [ ] **Step 4: Hand off to Duncan**

Announce: "Authoring scaffolding committed. To proceed: read
`priv/judgments/AUTHORING.md`, draft 25–30 queries into a new
`priv/judgments/queries.terms` based on the template, judge each one
blind, and tell me when it's locked. I will then run Task 20."

---

## Task 20: Lock judgments + final run

**Files:**
- Create: `workbench/eval_track2/priv/judgments/queries.terms` (the final, hand-authored set from Task 19)

- [ ] **Step 1: Verify the judgments file is well-formed**

Run:
```bash
cd workbench/eval_track2 && \
  erl -noshell -eval \
  '{ok, [Qs]} = file:consult("priv/judgments/queries.terms"),
   io:format("~p queries~n", [length(Qs)]),
   lists:foreach(
     fun({Id, Text, #{relevant := R, partial := P}}) ->
         io:format("  ~s: ~p relevant, ~p partial — ~s~n",
                   [Id, length(R), length(P), Text])
     end, Qs),
   halt().'
```

Expected: ~25–30 queries, each with at least one relevant passage.

- [ ] **Step 2: Commit the locked judgments**

```bash
cd /Users/oubiwann/lab/erlsci/hoopdb
git add workbench/eval_track2/priv/judgments/queries.terms
git commit -m "eval_track2: lock pre-registered judgments

Boundary 4. No edits to this file after this commit; any drift
invalidates the entire eval."
```

- [ ] **Step 3: Run regenerate-embeddings.sh (real Python step)**

Run:
```bash
cd workbench/eval_track2 && bin/regenerate-embeddings.sh
```

Expected: prints progress; ends with `OK: fixtures in _fixtures/`. Takes a few minutes (sentence-transformers on ~1500 chunks × 2 strategies + queries).

If the model download fails, check the README pin and your network. Do not silently fall back to a different model — that breaks reproducibility.

- [ ] **Step 4: Run the eval**

Run:
```bash
cd workbench/eval_track2 && bin/run-eval.sh
```

Expected: `OK: results in results/`. `results/grid.terms` populated; `results/report.md` populated.

- [ ] **Step 5: Inspect the report**

Run:
```bash
cat workbench/eval_track2/results/report.md
```

Look at: per-strategy retriever rankings, the chunking × retriever interaction, the gap between BM25 and the best vector/hybrid retriever per metric.

- [ ] **Step 6: NO commit of results**

`results/` is gitignored. Leave it. The committed artifacts (chunker + harness + judgments + regenerate script) are sufficient to reproduce.

---

## Task 21: Verdict + DESIGN.md proposal

**Files:**
- Create: `workbench/eval_track2/VERDICT.md`

This is the explicit, cost-framed verdict per the acceptance bar. Do NOT edit `DESIGN.md` directly — propose the §5/§6 diff in this file; CDC applies after review.

- [ ] **Step 1: Draft VERDICT.md from the results**

Open `workbench/eval_track2/results/report.md` and write
`workbench/eval_track2/VERDICT.md` answering, **with numbers**:

1. **Default chunking strategy.** Which of `fixed` vs `struct` wins on
   most metrics, by how much, and where does the other one win?
2. **BM25 vs vector vs hybrid as primary.** Which retriever has the best
   aggregate metric? By how much over the runner-up? Is the lead larger
   than the noise (note the small-corpus caveat)?
3. **Does the vector path earn its keep?** Frame the measured benefit
   (Δ in nDCG@10 / MRR over BM25-alone) against the cost (introducing
   a query-time embedding runtime per DESIGN.md §6). Recommend keep /
   demote-to-optional / drop, with the threshold of evidence behind the
   call.
4. **Proposed DESIGN.md edits.** Quote the current §5/§6 lines that the
   findings change and write the proposed replacements. Mark
   "PROPOSAL — CDC to apply after review."

Use the exact numeric values from `results/grid.terms`. No prose claims
unsupported by a number in the report.

- [ ] **Step 2: Commit**

```bash
git add workbench/eval_track2/VERDICT.md
git commit -m "eval_track2: cost-framed verdict + proposed DESIGN.md §5/§6 diff

Hand-off to CDC. DESIGN.md edits are PROPOSED here, not applied —
CDC reviews and applies."
```

- [ ] **Step 3: Hand back to CDC**

Announce to Duncan: "Track 2 implementation complete. Hand-off to CDC:
chunker, harness, judgments, regenerate step, results, and verdict are
all committed except for `_fixtures/`, `_chunks/`, and `results/`
(gitignored per licensing). VERDICT.md proposes the DESIGN.md §5/§6
edits for CDC to apply after review."

---

## Acceptance bar (per CDC brief)

After Task 21, verify all check:

- [ ] Pure-Erlang chunker with ≥2 strategies, traceable metadata — Tasks 4, 5, 6
- [ ] Judged eval corpus referenced in place; documented licensing — Tasks 1, 7
- [ ] Embedding fixtures with pinned model + committed regenerate step — Tasks 14, 15, 20
- [ ] Pre-registered, committed query+judgment set — Tasks 19, 20
- [ ] IR metrics over full chunking × retriever grid + fusion sweep — Tasks 8, 12, 16
- [ ] Results machine + human readable with caveats — Tasks 16, 17, 20
- [ ] Cost-framed verdict on BM25-as-primary + DESIGN.md proposal — Task 21

## Final verification before declaring done

- [ ] `cd workbench/eval_track2 && rebar3 compile` — zero warnings
- [ ] `cd workbench/eval_track2 && rebar3 xref` — clean
- [ ] `cd workbench/eval_track2 && rebar3 eunit` — all tests pass
- [ ] `cd workbench/eval_track2 && rebar3 dialyzer` — clean (if dialyzer
      plt is built; if not, add a Task 22 to build it)
- [ ] `git status` shows clean working tree; `_chunks/`, `_fixtures/`,
      `results/` all gitignored and untracked
