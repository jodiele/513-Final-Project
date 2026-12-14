# Query language

The language has two statements, `FIND` and `GET`, plus an `EXPLAIN` prefix.
Keywords are case-insensitive. A query may end with `;`. `--` starts a comment.

## Grammar (EBNF)

```
statement  := [ "EXPLAIN" [ "ANALYZE" ] ] ( find | get ) [ ";" ]

get        := "GET" [ "ID" ] INTEGER [ using ]

find       := "FIND" type { where | similar | limit | using }   -- each clause at most once, any order
type       := "IMAGE" | "IMAGES" | "AUDIO" | "CLIP" | "CLIPS"
            | "OBJECT" | "OBJECTS" | "SEGMENT" | "SEGMENTS"
where      := "WHERE" predicate { "AND" predicate }
predicate  := attr op literal
            | attr "BETWEEN" literal "AND" literal
            | attr "CONTAINS" STRING
            | "(" predicate ")"
op         := "=" | "!=" | "<>" | "<" | "<=" | ">" | ">="
similar    := "SIMILAR" "TO" target
target     := STRING                                -- file path or free text
            | "[" NUMBER { "," NUMBER } "]"         -- raw query vector
            | "ID" INTEGER                          -- the stored vector of an object
limit      := "LIMIT" INTEGER                       -- positive
using      := "USING" hint { "," hint }
hint       := "SCAN" | "INDEX" | "EXACT" | "ANN" | "FILTER_FIRST" | "VECTOR_FIRST"

attr       := IDENT                                 -- see "Attributes" below
literal    := STRING | NUMBER | "TRUE" | "FALSE" | IDENT
```

Tokens: `STRING` is single or double quoted (`''` or `\'` escapes a quote).
`NUMBER` is an integer or a float (`-2.5`, `3e-1`). `IDENT` is a letter or `_`
followed by letters, digits, `_` or `.`.

## Semantics

**Types.** `IMAGE` and `AUDIO` search one media type. `OBJECT` searches both.
`SEGMENT` searches 1 second audio windows; each result row is a clip plus
`start_sec`, and `WHERE` predicates apply to the parent clip. `FIND SEGMENT`
requires `SIMILAR TO`.

**Attributes.** Any top-level record field (`object_id`, `media_type`, `size`,
`timestamp`, `path`) or metadata key (`category`, `group`, `camera`, `device`,
`fold`, `esc10`, `duration`, `source_name`, ...). `metadata.category` is the
same as `category`, `id` is `object_id`, `type` is `media_type`. A record
without the attribute fails every predicate except `!=`.

**Comparisons.** Literals are coerced to the stored type, so `fold = '3'` and
`fold = 3` are the same. ISO timestamps compare as times, so
`timestamp > '2025-06-01'` works with full `2025-06-01T09:30:00` values.
`CONTAINS` is a case-insensitive substring test. `BETWEEN` is inclusive.

**SIMILAR TO.** A string that names an existing file, or ends in a media
extension, is a path; it is embedded with CLIP (images) or CLAP (audio) and
can only search its own media type. Any other string is free text, embedded
with the text tower of the model for the space being searched (so text can
search images, audio, segments, or both with `OBJECT`). `ID n` reuses object
n's stored vector. Results are ordered by cosine similarity (`score`).
Without `LIMIT`, similarity queries return 10 rows and metadata queries
return every match.

**FIND OBJECT ... SIMILAR TO 'text'** searches the image space and the audio
space separately and merges by score. CLIP and CLAP scores are not on the same
scale, so the merged order is only approximate; EXPLAIN says so.

**Hints** override the planner, mainly for benchmarks:

| Hint           | Effect                                                         |
|----------------|----------------------------------------------------------------|
| `SCAN`         | evaluate WHERE with a full catalog scan                        |
| `INDEX`        | use a hash index (error if no `=` predicate on an indexed attr)|
| `EXACT`        | brute force kNN                                                |
| `ANN`          | HNSW search (error if none is loaded)                          |
| `FILTER_FIRST` | hybrid: WHERE first, then exact kNN over the matches           |
| `VECTOR_FIRST` | hybrid: kNN with oversampling, then WHERE, widen if short      |

Conflicting pairs (`SCAN,INDEX`, `EXACT,ANN`, `FILTER_FIRST,VECTOR_FIRST`,
`FILTER_FIRST,ANN`) are rejected.

**EXPLAIN** prints the plan with estimated rows and costs and does not run the
query. **EXPLAIN ANALYZE** runs it and adds actual rows per operator.

## How the planner chooses

| Query shape               | Plan                                                                 |
|---------------------------|----------------------------------------------------------------------|
| `GET n`                   | hash index on `object_id`, else scan                                 |
| `WHERE` only              | hash index on the cheapest indexed `=` predicate, residual filter for the rest; full scan if no such predicate or if the scan is cheaper |
| `SIMILAR TO` only         | exact kNN if the space has at most 2,000 rows, else HNSW if cheaper  |
| `WHERE` + `SIMILAR TO`    | filter-first or vector-first, whichever has the lower estimated cost |

Selectivity comes from value counts collected when the database opens:
equality uses exact counts, ranges assume a uniform spread between min and
max, and `AND` multiplies (independence). The constants are in
`query/planner.py`.

## Examples

```
GET 42
FIND IMAGE WHERE category = 'dog' AND camera = 'drone' LIMIT 5
FIND AUDIO WHERE timestamp BETWEEN '2025-03-01' AND '2025-06-01' AND esc10 = TRUE
FIND AUDIO WHERE source_name CONTAINS '1-100'
FIND IMAGE SIMILAR TO 'a red sports car' LIMIT 5
FIND IMAGE SIMILAR TO 'data/images/17.png' LIMIT 5
FIND AUDIO WHERE device = 'phone' SIMILAR TO 'dog barking' LIMIT 10
FIND SEGMENT WHERE category = 'siren' SIMILAR TO 'siren wailing' LIMIT 5
FIND OBJECT SIMILAR TO 'rooster' LIMIT 10
FIND IMAGE WHERE camera = 'phone' SIMILAR TO ID 3 LIMIT 10 USING FILTER_FIRST
EXPLAIN ANALYZE FIND IMAGE WHERE camera = 'drone' SIMILAR TO 'a ship at sea' LIMIT 10
```
