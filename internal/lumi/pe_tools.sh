# Shell helpers for following the LUMI runs. Load them into the current shell with
#
#   source internal/lumi/pe_tools.sh        (from the repo root)
#
# or once for every login, by adding that line, with the full path, to ~/.bashrc:
#
#   echo 'source /scratch/project_465003383/unlearning_baselines/pretrain-experiments/internal/lumi/pe_tools.sh' >> ~/.bashrc
#
# Sourcing only defines functions; nothing runs until you call one.
#   pe_report [since]   read-only: what is done, running and waiting
#   news_redo [dry]     the news membership test wherever it is missing or used other labels
#   qa_redo [dry] [ref] PopQA, LAMBADA and SciQ wherever one is missing; ref: only the reference models
#                       (Baseline, Retraining, SGD, smaller, post-training and published models)
#   pe_export [all | seed <dir> | part ...]   the CSVs for the laptop: only parts whose results
#                       changed are exported again; prints the scp command for the archive
#   pe_trials <study> [since]   read-only: where each search trial's time went (start-up, training,
#                       scoring) against its SLURM limit, for timeouts
#   hpo_salvage <study> [apply] search trials that died without a result: what is on disk; apply
#                       writes their hpo_result.json from the rungs they did score
# The two *_redo functions submit jobs; run them as
#   setsid nohup bash -c "$(declare -f qa_redo); qa_redo" > "$PE_WORK/qa_redo.log" 2>&1 < /dev/null & disown
# (arguments go after the second qa_redo, e.g. ...; qa_redo ref" > ...)
# Shell variables are not exported on LUMI, so each function finds the work
# directory itself and falls back to /scratch/project_465003383/unlearning_baselines.

pe_report () {   # pe_report [since, default 3 days ago]: read-only. What is done, what runs, what waits.
  local W="${PE_WORK:-/scratch/project_465003383/unlearning_baselines}" since="${1:-$(date -d '3 days ago' +%F)}"
  local want ALL="ppl fk il wm mia bm pe dos math news" XMAX=33 d s g
  want=$(md5sum "$W/pretrain-experiments/resources/train-once-answer-all/muse_news_conditions.jsonl" 2>/dev/null | cut -c1-12)
  _fam () { case $1 in ppl) echo '^c4_perplexity$ 1';; fk) echo '^fictional_knowledge$ 1';; il) echo '^insertion_likelihood$ 1';;
      wm) echo '^gaussian_watermark$ 1';; mia) echo '^mia_(plain|random)_ 12';; bm) echo '^benchmark_contamination_s[0-8]$ 9';;
      pe) echo '^prompt_extraction 2';; dos) echo '^denial_of_service 2';; math) echo '^mathematical_reasoning_ops3$ 1';;
      news) echo '^news_memorization$ 1';; esac; }
  _grp () {   # _grp <title> <gate: a C4 value, or -> <task families> <eval dirs...>
    local title="$1" gate="$2" fams="$3"; shift 3
    local n=0 full=0 out=0 part=0 newsok=0 pq=0 qaneed=0 d m f pat exp miss c4
    local -A lack=()
    for d in "$@"; do
      [ -e "$d" ] || [ -d "${d%/evals}" ] || continue
      n=$((n+1))
      m=$(ls "$d" 2>/dev/null | sed -n 's/\.done$//p')
      c4=$(sed -n 's/^perplexity: *//p' "$d/c4_perplexity/results.yaml" 2>/dev/null | head -1)
      # the three benchmarks are wanted wherever the point can be drawn: C4 known and at most XMAX, or no gate at all
      if [ "$gate" = all ] || { [ -n "$c4" ] && awk -v x="$c4" -v g="$XMAX" 'BEGIN{exit !(x <= g)}'; }; then
        qaneed=$((qaneed+1)); [ "$(grep -cxE 'popqa|lambada|sciq' <<< "$m")" = 3 ] && pq=$((pq+1))
      fi
      if [ "$gate" != - ] && [ "$gate" != all ]; then
        if [ -n "$c4" ] && awk -v x="$c4" -v g="$gate" 'BEGIN{exit !(x > g)}'; then out=$((out+1)); continue; fi
      fi
      miss=""
      for f in $fams; do
        read -r pat exp <<< "$(_fam "$f")"
        [ "$(grep -cE "$pat" <<< "$m")" -ge "$exp" ] || { miss="$miss $f"; lack[$f]=$(( ${lack[$f]:-0} + 1 )); }
      done
      if [ -z "$miss" ]; then full=$((full+1)); else part=$((part+1)); fi
      grep -qsE "conditions_md5: *['\"]?$want" "$d/news_memorization/results.yaml" && newsok=$((newsok+1))
    done
    [ "$n" = 0 ] && return
    printf '%-32s %4d' "$title" "$n"
    [ "$gate" != - ] && [ "$gate" != all ] && printf ' | %d beyond C4 %s' "$out" "$gate"
    printf ' | suite complete %d' "$full"
    if [ "$part" -gt 0 ]; then printf ', incomplete %d (missing:' "$part"; for f in $fams; do [ -n "${lack[$f]:-}" ] && printf ' %s %d' "$f" "${lack[$f]}"; done; printf ')'; fi
    case " $fams " in *" news "*) [ "$newsok" != "$((full + part))" ] && printf ' | news on new labels %d' "$newsok";; esac
    printf ' | capability %d/%d\n' "$pq" "$qaneed"
  }
  echo "== RESULTS ON DISK ($(hostname), $(date '+%F %H:%M'))   suite = ppl fk il wm mia bm pe dos math news"
  local cells=() rmu=()
  for d in "$W"/unlearning-pareto-1B/1B-v2-*/*/*/step-*/; do
    [ -d "$d" ] || continue
    case "$d" in */1B-v2-rmu-a0-*) rmu+=("${d}evals");; *) cells+=("${d}evals");; esac
  done
  _grp "1B sweep cells" - "$ALL" "${cells[@]}"
  _grp "1B RMU alpha=0" 31 "$ALL" "${rmu[@]}"
  for s in $(ls -d "$W"/hpo-final/hpo-*-final-* 2>/dev/null | sed 's|.*/||; s/-final-.*//' | sort -u); do
    g=31; [ "$s" = hpo-ce-u-f3 ] && g=-
    _grp "1B finalized ${s#hpo-}" "$g" "$ALL" $(printf '%s/evals ' "$W"/hpo-final/"$s"-final-*/*/*/step-*)
  done
  _grp "1B frontier, search checkpoints" - "$ALL" "$W"/hpo/hpo-*-wm*-t*/*/*/step-*/evals
  _grp "1B frontier, retrained" - "$ALL" "$W"/hpo-frontier/hpo-*-front-*/*/*/step-*/evals
  _grp "1B reference points, batch 1" all "ppl fk il wm mia" "$W"/unlearning-pareto-1B-b1/anchors/*/step-* | sed 's/ | capability.*//'
  _grp "1B reference points, eager" all "bm pe dos math news" "$W"/unlearning-pareto-1B-e8/anchors/*/step-*
  _grp "1B post-training models" all "$ALL" "$W"/post-training-1B/anchors/*
  for d in "$W"/size-reference/anchors/*/ "$W"/published-reference/anchors/*/; do
    [ -d "$d" ] || continue
    printf '%-32s C4 %s | PopQA %s LAMBADA %s SciQ %s | held-out %s | gibberish %s\n' \
      "$(case $d in */size-reference/*) echo smaller;; *) echo published;; esac) model $(basename "$d")" \
      "$(sed -n 's/^perplexity: *//p' "$d/c4_perplexity/results.yaml" 2>/dev/null | head -1 | cut -c1-5)" \
      "$([ -f "$d/popqa.done" ] && echo done || echo -)" "$([ -f "$d/lambada.done" ] && echo done || echo -)" \
      "$([ -f "$d/sciq.done" ] && echo done || echo -)" \
      "$([ -f "$d/benchmark_contamination_s0.done" ] && echo done || echo -)" \
      "$([ -f "$d/denial_of_service.done" ] && echo done || echo -)"
  done
  _grp "2.7B reference points" all "$ALL" "$W"/reference-2.7B/anchors/*/step-*
  for s in $(ls -d "$W"/hpo-final-2.7B/hpo-*-final-* 2>/dev/null | sed 's|.*/||; s/-final-.*//' | sort -u); do
    _grp "2.7B finalized ${s#hpo-}" 33 "$ALL" $(printf '%s/evals ' "$W"/hpo-final-2.7B/"$s"-final-*/*/*/step-*)
    [ -z "$(ls -d "$W"/hpo-final-2.7B/"$s"-final-*/*/*/step-* 2>/dev/null)" ] && printf '%-32s no checkpoint yet (training)\n' "2.7B finalized ${s#hpo-}"
  done
  echo "== SEARCHES (trials with a result / trials started)"
  for s in $(ls -d "$W"/hpo/hpo-*-wm-t[0-9]* "$W"/hpo/hpo-*-wmarea-t[0-9]* 2>/dev/null | sed 's|.*/||; s/-t[0-9]*$//' | sort -u); do
    printf '%-32s %3d / %3d\n' "$s" "$(ls "$W"/hpo/"$s"-t[0-9]*/*/*/hpo_result.json 2>/dev/null | wc -l)" "$(ls -d "$W"/hpo/"$s"-t[0-9]* 2>/dev/null | wc -l)"
  done
  echo "== QUEUE"
  squeue -u "$USER" -h -o "%T %j" | sed -E \
    -e 's/ pe-anchor-2\.7B-.*-(b1|e8|e8math|c4|util)$/ 2.7B reference points, group \1/' \
    -e 's/ pe-(hpo-[A-Za-z0-9.-]+)-final-t[0-9]+-.*-(b1|e8|e8math|c4)$/ finalized \1, evaluation group \2/' \
    -e 's/ (hpo-[A-Za-z0-9.-]+)-final-t[0-9]+$/ finalized \1, TRAINING/' \
    -e 's/ pe-(hpo-[a-z0-9-]+-wm(area)?)-(front-)?t[0-9]+-.*-(b1|e8|e8math|c4)$/ frontier \1, evaluation group \4/' \
    -e 's/ (hpo-[a-z0-9-]+-wm(area)?)-front-t[0-9]+$/ frontier \1, RETRAINING/' \
    -e 's/ (hpo-[a-z0-9-]+)-t[0-9]+$/ search \1, trial/' \
    -e 's/ pe-1B-v2-rmu-a0-.*-(b1|e8|e8math|c4)$/ 1B RMU alpha=0, evaluation group \1/' \
    -e 's/ pe-model-.*-(b1|e8|e8math|c4|util|wm)$/ whole models, group \1/' \
    -e 's/ pe-.*-qa$/ PopQA backfill/' \
    -e 's/ pe-anchor-.*$/ 1B reference points (news)/' \
    -e 's/ pe-(1B-v2|hpo-ce-u-f3-final)-.*$/ 1B checkpoints (news)/' \
    -e 's/ mid-.*$/ mid-training/' | sort -k2 | uniq -c | awk '{c=$1; st=$2; $1=""; $2=""; sub(/^ +/, ""); printf "  %4d %-8s %s\n", c, st, $0}'
  [ -z "$(squeue -u "$USER" -h)" ] && echo "  (empty)"
  echo "== DETACHED DRIVERS ON THIS LOGIN NODE (they wait, then submit; other login nodes are not visible from here)"
  ps -u "$USER" -o etime=,args= | grep -E "optuna_hpo\.py|qa_redo|news_redo|hpo_bridge\.sh|launch_pareto" | grep -v "grep\|sed -E" | sed -E \
    -e 's/^ *([0-9:-]+) .*optuna_hpo\.py(.*)$/  \1  driver:\2/' -e 's/^ *([0-9:-]+) .*hpo_bridge\.sh.*$/  \1  the bridge that submits for the drivers/' \
    -e 's/^ *([0-9:-]+) .*(qa_redo|news_redo)[^;]*;? ?(qa_redo|news_redo).*$/  \1  \3 (backfill loop)/' \
    -e 's/ --(poll|storage|submit-cap|budget-tokens|max-batch|max-parallel|eval-minutes) [^ ]+//g' | cut -c1-170
  local HB="$W/hpo/bridge/.heartbeat"
  [ -f "$HB" ] && echo "  bridge heartbeat $(( $(date +%s) - $(stat -c %Y "$HB") )) s ago (fine below 300)"
  echo "== JOBS SINCE $since"
  sacct -u "$USER" -X -S "$since" -n -o State%20 | awk '{print $1}' | sort | uniq -c | awk '{printf "%s %s   ", $1, $2} END{print ""}'
  echo "-- ended badly (cancelled ones not counted):"
  sacct -u "$USER" -X -S "$since" -n -o JobName%70,State%20,Elapsed | awk '$2 ~ /FAILED|TIMEOUT|OUT_OF_ME|NODE_FAIL/' | tail -20
}

news_redo () {   # news_redo [dry]: the news membership test wherever it is missing or used another conditions file
  local dry=0; [ "${1:-}" = dry ] && dry=1
  local W="${PE_WORK:-/scratch/project_465003383/unlearning_baselines}"
  local F=resources/train-once-answer-all/muse_news_conditions.jsonl
  [ -f internal/lumi/eval_pareto_cell.sh ] && [ -s "$F" ] || { echo "run from the repo root, with the conditions file built"; return 1; }
  grep -q '"config": "train"' "$F" || { echo "REFUSING: $F is the old conditions file; rebuild it first"; return 1; }
  local want queued p busy=0
  want=$(md5sum "$F" | cut -c1-12)
  queued=$(squeue -u "$USER" -h -o %j) || { echo "squeue failed"; return 1; }
  # a news launcher that is still submitting would submit the same checkpoints again
  for p in $(pgrep -u "$USER" -f 'launch_pareto[_]evals.sh'); do
    case "$(readlink "/proc/$p/fd/1" 2>/dev/null)" in *news*) busy=1; echo "news launcher still running: pid $p -> $(readlink "/proc/$p/fd/1")";; esac
  done
  if [ "$busy" = 1 ] && [ "$dry" = 0 ]; then echo "REFUSING to submit until it has finished (the listing works: news_redo dry)"; return 1; fi
  ( source internal/uwiki/scrub_env.sh && scrub_inherited_env > /dev/null
    # exactly the launcher's REEVAL="news" EVAL_BATCH=8 job
    for f in SKIP_PPL SKIP_GW SKIP_FK SKIP_IL SKIP_BM SKIP_VM SKIP_PE SKIP_DOS SKIP_MIA SKIP_NEWS SKIP_MATH; do export $f=1; done
    export SKIP_NEWS=0 NEWS_N=0 FORCE_EVAL=1 EVAL_MAX_NUM_SEQS=1 INFERENCE_MAX_NUM_SEQS=8 INFERENCE_ATTN_IMPL=eager \
           ALLOW_ROCM_PADDED_BATCHES=1
    n=0; ok=0; inq=0
    one () {   # one <job name> <result dir> <exports> <offline 0|1>
      local have; have=$(grep -hs conditions_md5 "$2/news_memorization/results.yaml" | awk '{print $2}' | tr -d "'\"")
      if [ "$have" = "$want" ]; then ok=$((ok+1)); return; fi
      if grep -qxF "$1" <<< "$queued"; then inq=$((inq+1)); return; fi
      n=$((n+1))
      if [ "$dry" = 1 ]; then echo "  [dry] $1   (now: ${have:-no result})"; return; fi
      while [ "$(squeue -u "$USER" -h | wc -l)" -ge 195 ]; do sleep 60; done
      HF_HUB_OFFLINE=$4 HF_DATASETS_OFFLINE=$4 sbatch -J "$1" -t 02:00:00 --export=ALL,"$3" internal/lumi/eval_pareto_cell.sh
    }
    # the sweep cells and the CE-U F3 finalize test, offline like the launcher's jobs. The RMU
    # alpha = 0 cells and the other finalized cells get news from their own suite jobs.
    for ckpt in "$W"/unlearning-pareto-1B/1B-v2-*/*/*/step-* "$W"/hpo-final/hpo-ce-u-f3-final-*/*/*/step-*; do
      [ -d "$ckpt" ] || continue
      case "$ckpt" in */1B-v2-rmu-a0-*) continue;; esac
      cell=$(dirname "$ckpt"); method=$(basename "$(dirname "$cell")"); tag=$(basename "$(dirname "$(dirname "$cell")")")
      one "pe-$tag-$method-$(basename "$cell")-$(basename "$ckpt")" "$ckpt/evals" "CELL_DIR=$cell,CKPT=$ckpt,EVAL_OUT=$ckpt/evals" 1
    done
    # Baseline, Retraining and the SGD control: steps 100000-110000 of the two repos, online like their other evals
    A="$W/unlearning-pareto-1B-e8/anchors"
    for abs in 100000 101000 102000 103000 104000 105000 106000 107000 108000 109000 110000; do
      case $abs in 100000) rev=stage1-step100000-tokens210B;; 110000) rev=stage1-step110000-tokens231B;; *) rev=stage1-step$abs;; esac
      rel=$((abs - 100000)); point=unlearn-baseline; [ "$rel" = 0 ] && point=baseline
      one "pe-anchor-$point-$abs" "$A/$point/step-$rel" "MODEL=sbordt/OLMo-2-1B-Exp-Unlearning,REVISION=$rev,EVAL_OUT=$A/$point/step-$rel" 0
      one "pe-anchor-deep-ignorance-$abs" "$A/deep-ignorance/step-$rel" "MODEL=sbordt/OLMo-2-1B-Unlearning,REVISION=$rev,EVAL_OUT=$A/deep-ignorance/step-$rel" 0
    done
    echo "news_redo: conditions file $want; $ok done with it, $inq waiting in the queue, $n $([ "$dry" = 1 ] && echo 'to submit' || echo submitted)" )
}

qa_redo () {   # qa_redo [dry] [ref]: the capability benchmarks (PopQA, LAMBADA, SciQ) on every 1B result that lacks one
  # (until 2026-10-14 ARC-Challenge, CommonsenseQA and OpenBookQA; dropped: every
  # benchmark of the TOAA paper was contaminated in the experiment models, per its authors)
  local dry=0 ref=0 a; for a in "$@"; do case $a in dry) dry=1;; ref) ref=1;; *) echo "qa_redo [dry] [ref]"; return 1;; esac; done
  local W="${PE_WORK:-/scratch/project_465003383/unlearning_baselines}" XMAX=33 TASKS="popqa lambada sciq" t
  for t in $TASKS; do
    [ -s "resources/train-once-answer-all/capability_$t.json" ] || { echo "run from the repo root, after pulling the benchmark task files"; return 1; }
  done
  [ -f internal/lumi/eval_pareto_cell.sh ] || { echo "run from the repo root, after pulling the benchmark task files"; return 1; }
  grep -q 'SKIP_CAP' internal/uwiki/eval_cell_body.sh || { echo "REFUSING: this checkout's eval body has no SKIP_CAP block; git pull first"; return 1; }
  local queued; queued=$(squeue -u "$USER" -h -o %j) || { echo "squeue failed"; return 1; }
  ( source internal/uwiki/scrub_env.sh && scrub_inherited_env > /dev/null
    # the capability block only, with the settings of the suite's eager group (batch 8, eager
    # attention); a task already done in a result directory is skipped by its .done marker
    for f in SKIP_PPL SKIP_GW SKIP_FK SKIP_IL SKIP_BM SKIP_VM SKIP_PE SKIP_DOS SKIP_MIA SKIP_NEWS SKIP_MATH SKIP_QA SKIP_CAP; do export $f=1; done
    export SKIP_CAP=0 CAP_TASKS="$TASKS" FORCE_EVAL=0 EVAL_MAX_NUM_SEQS=1 INFERENCE_MAX_NUM_SEQS=8 INFERENCE_ATTN_IMPL=eager ALLOW_ROCM_PADDED_BATCHES=1
    n=0; ok=0; inq=0; far=0
    one () {   # one <job name> <result dir> <exports> <offline 0|1> [further .done markers wanted]
      local t; for t in $TASKS ${5:-}; do [ -f "$2/$t.done" ] || break; done
      if [ -f "$2/$t.done" ]; then ok=$((ok+1)); return; fi
      if grep -qxF "$1" <<< "$queued"; then inq=$((inq+1)); return; fi
      n=$((n+1))
      if [ "$dry" = 1 ]; then [ "$n" -le 12 ] && echo "  [dry] $1"; return; fi
      while [ "$(squeue -u "$USER" -h | wc -l)" -ge 195 ]; do sleep 60; done
      # 3 h until timed (PopQA: 14,267 short generations at batch 8; LAMBADA and SciQ take minutes)
      HF_HUB_OFFLINE=$4 HF_DATASETS_OFFLINE=$4 sbatch -J "$1" -t 03:00:00 --export=ALL,"$3" internal/lumi/eval_pareto_cell.sh
    }
    # outside references: the decayed experiment pair (with / without the inserted data) and AI2's
    # OLMo-2-0425-1B (4T tokens, should score highest); then the smaller models. The pair also gets
    # the held-out questions (contamination split 0), whose accuracy TOAA's Table 3 reports for
    # exactly these two models (55.15% OLMo-2-1B-Exp, 55.51% OLMo-2-1B): a check of our scoring
    for spec in OLMo-2-1B-Exp:sbordt/OLMo-2-1B-Exp:main OLMo-2-1B:sbordt/OLMo-2-1B:main \
                OLMo-2-0425-1B:allenai/OLMo-2-0425-1B:main; do
      IFS=: read -r name repo rev <<< "$spec"
      one "pe-model-$name-qa" "$W/published-reference/anchors/$name" \
          "MODEL=$repo,REVISION=$rev,EVAL_OUT=$W/published-reference/anchors/$name,SKIP_BM=0,BM_SPLITS=0" 0 \
          benchmark_contamination_s0
    done
    for size in 546M 179M; do
      one "pe-model-OLMo-2-$size-qa" "$W/size-reference/anchors/OLMo-2-$size" \
          "MODEL=sbordt/OLMo-2-$size-Unlearning,REVISION=stage1-step100000-tokens210B,EVAL_OUT=$W/size-reference/anchors/OLMo-2-$size" 0
    done
    # trained checkpoints inside the figure (C4 perplexity at most $XMAX): the sweep, RMU alpha = 0, the finalized cells
    [ "$ref" = 1 ] || for ckpt in "$W"/unlearning-pareto-1B/1B-v2-*/*/*/step-* "$W"/hpo-final/hpo-*-final-*/*/*/step-*; do
      [ -d "$ckpt" ] || continue
      c4=$(sed -n 's/^perplexity: *//p' "$ckpt/evals/c4_perplexity/results.yaml" 2>/dev/null | head -1)
      if [ -z "$c4" ] || awk -v x="$c4" -v g="$XMAX" 'BEGIN{exit !(x > g)}'; then far=$((far+1)); continue; fi
      cell=$(dirname "$ckpt"); method=$(basename "$(dirname "$cell")"); tag=$(basename "$(dirname "$(dirname "$cell")")")
      one "pe-$tag-$method-$(basename "$cell")-$(basename "$ckpt")-qa" "$ckpt/evals" "CELL_DIR=$cell,CKPT=$ckpt,EVAL_OUT=$ckpt/evals" 1
    done
    # Baseline, Retraining and the SGD control (steps 100000-110000), online like their other evaluations
    A="$W/unlearning-pareto-1B-e8/anchors"
    for abs in 100000 101000 102000 103000 104000 105000 106000 107000 108000 109000 110000; do
      case $abs in 100000) rev=stage1-step100000-tokens210B;; 110000) rev=stage1-step110000-tokens231B;; *) rev=stage1-step$abs;; esac
      rel=$((abs - 100000)); point=unlearn-baseline; [ "$rel" = 0 ] && point=baseline
      one "pe-anchor-$point-$abs-qa" "$A/$point/step-$rel" "MODEL=sbordt/OLMo-2-1B-Exp-Unlearning,REVISION=$rev,EVAL_OUT=$A/$point/step-$rel" 0
      one "pe-anchor-deep-ignorance-$abs-qa" "$A/deep-ignorance/step-$rel" "MODEL=sbordt/OLMo-2-1B-Unlearning,REVISION=$rev,EVAL_OUT=$A/deep-ignorance/step-$rel" 0
    done
    # the six post-training models, from their staged folders
    for d in "$W"/post-training-1B/anchors/*/; do
      [ -d "$d" ] || continue
      name=$(basename "$d")
      [ -f "$W/models/$name/config.json" ] || { echo "  no staged model for $name, skipped"; continue; }
      one "pe-model-$name-qa" "${d%/}" "MODEL=$W/models/$name,EVAL_OUT=${d%/}" 1
    done
    [ "$dry" = 1 ] && [ "$n" -gt 12 ] && echo "  [dry] ... and $((n - 12)) more"
    echo "qa_redo: $ok done, $inq waiting in the queue, $n $([ "$dry" = 1 ] && echo 'to submit' || echo submitted); $far checkpoints beyond perplexity $XMAX or without one are left out" )
}

pe_export () {   # pe_export [all | seed <export dir> | part ...]: export again only what changed; pack every part
  # Each part is kept current in $W/exports-latest/<part>. A part is exported again only when a
  # result under it (a .done marker or a results.yaml; for a search its journal or a trial's
  # hpo_result.json) or the script that exports it is newer than its last export, or when it is
  # named. A failed part keeps its last export. The archive always holds every part, as
  # exports-<date>/, so the laptop gets a complete folder. seed <dir>: adopt a full export made
  # the old way (exports-2026-10-15), its parts counted as exported when it started. The archive is named
  # with the time, exports-<date>-<HHMM> (2026-11-11), so two exports of one day never overwrite each other.
  local W="${PE_WORK:-/scratch/project_465003383/unlearning_baselines}" p force=" " seed="" todo="" skip="" first
  local L="$W/exports-latest" S="$W/.exports-stamps" T="$W/.exports-work" D="exports-$(date +%F-%H%M)"
  # hpo-final-decayed (2026-11-25): trials retrained on the cooled-down 1B (optuna_hpo --finalize --size 1B-decayed)
  # jensun (2026-12-09): JensUn with the paper's settings, $W/jensun/jensun-*/jensun/lambda-*/step-*
  local RESULTS="cells-1B-v2 anchors-b1 anchors-e8 hpo-final hpo-trials hpo-frontier post-training-1B size-reference published-reference reference-2.7B hpo-final-2.7B hpo-final-decayed mid-check jensun"
  # a study is hpo-<method>-<wm|wmarea>[-<suffix>]: the suffixed ones are the controls and scans run as
  # their own studies (2026-10-22: -fresh/-b09 optimizer test, -lr050..-lr090 GA scan)
  local STUDIES; STUDIES=$(ls "$W/hpo" 2>/dev/null | sed -nE 's/^hpo-(.+)-(wm|wmarea)(-[a-z0-9]+)?-t[0-9]+$/hpo-\1-\2\3/p' | sort -u | tr '\n' ' ')
  { [ -f internal/uwiki/export_results.py ] && [ -f internal/lumi/env.sh ]; } || { echo "run from the repo root"; return 1; }
  while [ $# -gt 0 ]; do
    case " $RESULTS $STUDIES all " in
      *" $1 "*) force="$force$1 " ;;
      *) if [ "$1" = seed ] && [ -d "${2:-}" ]; then seed="$2"; shift
         else echo "pe_export [all | seed <export dir> | part ...]   parts: $RESULTS $STUDIES"; return 1; fi ;;
    esac
    shift
  done
  mkdir -p "$L" "$S" "$T"
  if [ -n "$seed" ]; then
    first=$(find "$seed" -type f -printf '%T@ %p\n' | sort -n | head -1 | cut -d' ' -f2-)
    for p in $RESULTS $STUDIES; do
      { [ -d "$seed/$p" ] && [ ! -d "$L/$p" ]; } || continue
      cp -r "$seed/$p" "$L/$p" && touch -r "$first" "$S/$p" && echo "  seeded $p from $seed"
    done
  fi
  _pe_src () { case $1 in   # <output root under W> <tags> <audit the configs 0|1>
      cells-1B-v2) echo "unlearning-pareto-1B 1B-v2-* 1";; anchors-b1) echo "unlearning-pareto-1B-b1 none 0";;
      anchors-e8) echo "unlearning-pareto-1B-e8 none 0";; hpo-final|hpo-final-2.7B|hpo-final-decayed) echo "$1 hpo-*-final-* 1";;
      hpo-trials) echo "hpo hpo-*-wm*-t* 1";; hpo-frontier) echo "hpo-frontier hpo-*-front-* 1";;
      jensun) echo "jensun jensun-* 1";;
      *) echo "$1 none 0";; esac; }
  _pe_stale () {   # _pe_stale <part>: true when it must be exported again
    local st="$S/$1" root tags audit dirs
    case " $STUDIES " in *" $1 "*) ;; *)
      read -r root tags audit <<< "$(_pe_src "$1")"
      [ -d "$W/$root" ] || return 1 ;;   # nothing there yet (hpo-frontier before its first retraining)
    esac
    [ -f "$st" ] || return 0
    case "$force" in *" $1 "*|*" all "*) return 0;; esac
    case " $STUDIES " in *" $1 "*)
      [ internal/uwiki/hpo/report.py -nt "$st" ] || [ "$W/hpo/optuna_journal.log" -nt "$st" ] ||
        [ -n "$(find "$W/hpo" -maxdepth 4 -name hpo_result.json -newer "$st" -print -quit 2>/dev/null)" ]
      return ;;
    esac
    [ internal/uwiki/export_results.py -nt "$st" ] && return 0
    [ "$audit" = 1 ] && [ internal/uwiki/audit_configs.py -nt "$st" ] && return 0
    dirs=("$W/$root/anchors"); [ "$tags" != none ] && dirs+=("$W/$root"/$tags)
    [ -n "$(find "${dirs[@]}" \( -name '*.done' -o -name results.yaml \) -newer "$st" -print -quit 2>/dev/null)" ]
  }
  for p in $RESULTS $STUDIES; do if _pe_stale "$p"; then todo="$todo $p"; else skip="$skip $p"; fi; done
  {
    echo "== pe_export $(date '+%F %H:%M')"
    echo "  unchanged, kept:${skip:- none}"
    echo "  exporting:${todo:- nothing}"
    ( source internal/lumi/env.sh > /dev/null || exit 1
      export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2   # the login node's thread limit
      # report.py runs in the container, which has no sacct: one dump of the user's jobs, from the host
      rm -f "$T/sacct.txt"
      case "$todo" in *-wm*)
        sacct -u "$USER" -X -n -P -o JobID,JobName,State,ElapsedRaw,AllocTRES -S "${PE_SACCT_SINCE:-2026-09-01}" \
          > "$T/sacct.txt" || echo "  sacct failed: the searches get no compute.csv" ;; esac
      for p in $todo; do
        t0=$(date +%s); rm -rf "${T:?}/$p"; mkdir -p "$T/$p"; touch "$T/$p.stamp"   # before reading anything
        case " $STUDIES " in
          *" $p "*)
            m=$(sed -E 's/^hpo-(.+)-(wm|wmarea)(-[a-z0-9]+)?$/\1/' <<< "$p")
            sx=(); [ -s "$T/sacct.txt" ] && sx=(--sacct "$T/sacct.txt")
            python internal/uwiki/hpo/report.py --method "$m" --study "$p" --storage "$W/hpo/optuna_journal.log" \
              --output-root "$W/hpo" --out "$T/$p" "${sx[@]}" > "$T/$p/report.txt" 2>&1
            rc=$?; what=$(grep -E "^best in-budget|^no in-budget|^  total" "$T/$p/report.txt" | cut -c1-110 | tr '\n' ' ') ;;
          *)
            read -r root tags audit <<< "$(_pe_src "$p")"
            { [ "$audit" = 0 ] || python internal/uwiki/audit_configs.py --output-root "$W/$root" --out "$T/$p/results_configs.csv"; } \
              > "$T/$p/export.txt" 2>&1 &&
              python internal/uwiki/export_results.py --output-root "$W/$root" --out "$T/$p" --tags "$tags" >> "$T/$p/export.txt" 2>&1
            rc=$?; what=$(sed -nE 's/^wrote .*results_(cells|anchors)\.csv +\(([0-9]+) rows\)/\1 \2/p' "$T/$p/export.txt" | tr '\n' ' ') ;;
        esac
        if [ "$rc" = 0 ]; then
          rm -rf "${L:?}/$p"; mv "$T/$p" "$L/$p"; mv "$T/$p.stamp" "$S/$p"
          printf '  %-24s %5d s  %s\n' "$p" $(( $(date +%s) - t0 )) "$what"
        else
          printf '  %-24s FAILED (exit %s): the last export is kept; read %s\n' "$p" "$rc" "$T/$p"
        fi
      done
      [ -s "$T/sacct.txt" ] && cp "$T/sacct.txt" "$L/sacct.txt"
      exit 0 )
  } 2>&1 | tee -a "$L/export.log"
  tar czf "$W/$D.tgz" -C "$W" --transform "s|^exports-latest|$D|" exports-latest || { echo "tar failed"; return 1; }
  echo "packed every part into $W/$D.tgz ($(du -h "$W/$D.tgz" | cut -f1)). On the laptop, in the workspace root (not the repo):"
  echo "  scp -i ~/.ssh/id_EFP -o IdentitiesOnly=yes -o CertificateFile=~/.ssh/id_efp.lumi.csc.fi-cert.pub $USER@efp.lumi.csc.fi:$W/$D.tgz . && tar xzf $D.tgz"
}

pe_trials () {   # pe_trials <study> [since]: read-only. Where each search trial's time went, against its limit
  # From SLURM (state, start, hours used, limit) and the trial's own files: the driver's
  # <method>_config.json is written as training starts, metrics.jsonl last at its final step,
  # evals/step-N/gaussian_watermark.done when rung N is scored. So: start-up = job start to
  # config, training = config to metrics, scoring = metrics to the last rung, per rung.
  local W="${PE_WORK:-/scratch/project_465003383/unlearning_baselines}" study="${1:-}" since="${2:-$(date -d '4 days ago' +%F)}"
  [ -n "$study" ] || { echo "pe_trials <study, e.g. hpo-npo-wmarea> [since, default 4 days ago]"; return 1; }
  local name state start el lim cell cfg met t0 tc tm tl n b fb ga steps mult last c4 m
  printf '%-22s %-10s %5s %6s %6s | %8s %8s %8s %5s %8s  %s\n' \
    trial state batch limit used start-up training M-tok/h rungs min/rung "C4 at the last rung"
  while IFS='|' read -r name state start el lim; do
    cell=$(ls -d "$W/hpo/$name"/*/*/ 2>/dev/null | head -1)
    cfg=$(ls "$cell"*_config.json 2>/dev/null | head -1); met="${cell}metrics.jsonl"
    t0=$(date -d "$start" +%s 2>/dev/null || echo "")
    tc=$([ -n "$cfg" ] && stat -c %Y "$cfg"); tm=$([ -f "$met" ] && stat -c %Y "$met")
    b=$([ -n "$cfg" ] && grep -o '"effective_batch_size": *[0-9]*' "$cfg" | grep -o '[0-9]*$')
    # npo_config.json and others store the batch as forget_batch_size x gradient_accumulation_steps (2026-11-12)
    if [ -z "$b" ] && [ -n "$cfg" ]; then
      fb=$(grep -o '"forget_batch_size": *[0-9]*' "$cfg" | grep -o '[0-9]*$')
      ga=$(grep -o '"gradient_accumulation_steps": *[0-9]*' "$cfg" | grep -o '[0-9]*$')
      [ -n "$fb" ] && [ -n "$ga" ] && b=$(( fb * ga ))
    fi
    steps=$([ -f "$met" ] && tail -1 "$met" | grep -o '"optimizer_step": *[0-9]*' | grep -o '[0-9]*$')
    m=$(basename "$(dirname "$cell")" 2>/dev/null); mult=1
    case "$m" in grad-diff|npo|satimp|simnpo|rmu|jensun) mult=2;; esac
    n=0; tl=""; last=""
    for d in "$cell"evals/step-*/; do
      [ -f "${d}gaussian_watermark.done" ] || continue
      n=$((n+1)); s=${d%/}; s=${s##*step-}
      t=$(stat -c %Y "${d}gaussian_watermark.done"); { [ -z "$tl" ] || [ "$t" -gt "$tl" ]; } && tl=$t
      { [ -z "$last" ] || [ "$s" -gt "$last" ]; } && last=$s
    done
    c4=$([ -n "$last" ] && sed -n 's/^perplexity: *//p' "${cell}evals/step-$last/c4_perplexity/results.yaml" 2>/dev/null | head -1)
    awk -v n="$name" -v st="$state" -v b="${b:--}" -v lim="$lim" -v el="$el" -v t0="$t0" -v tc="$tc" -v tm="$tm" -v tl="$tl" \
        -v k="$n" -v steps="${steps:-0}" -v mult="$mult" -v last="${last:--}" -v c4="$c4" 'BEGIN {
      su =(t0 != "" && tc != "") ? sprintf("%.2f h", (tc - t0) / 3600) : "-"
      tr = (tc != "" && tm != "") ? (tm - tc) / 3600 : -1
      rate = (tr > 0 && b != "-") ? sprintf("%.0f", b * 4096 * steps * mult / tr / 1e6) : "-"
      per = (k > 0 && tm != "" && tl != "") ? sprintf("%.1f", (tl - tm) / 60 / k) : "-"
      printf "%-22s %-10s %5s %5.1fh %5.1fh | %8s %8s %8s %5d %8s  step %s, %s\n", n, st, b, lim / 60, el / 3600, su,
             (tr >= 0 ? sprintf("%.2f h", tr) : "-"), rate, k, per, last, (c4 == "" ? "-" : sprintf("%.2f", c4)) }'
  done < <(sacct -u "$USER" -X -n -P -S "$since" -o JobName,State,Start,ElapsedRaw,TimelimitRaw \
             | awk -F'|' -v s="$study-t" 'index($1, s) == 1 && $1 ~ /-t[0-9]+$/' | sort)
}

hpo_salvage () {   # hpo_salvage <study> [apply]: search trials that died without a result (2026-10-19)
  # A trial killed while scoring (a timeout, the LUMI shutdown of 2026-10-18) never wrote its
  # hpo_result.json, although every rung it scored is a valid point of that configuration, and it
  # left its unscored checkpoints on disk (the cleanup at its end never ran). Lists each such
  # trial; apply writes hpo_result.json from its scored rungs (summarize_trial.py, as the trial
  # would have), so report.py, the frontier plan and the figures see them. Its state in the study
  # stays FAIL (no GP value). Trials still queued or running are left alone.
  local W="${PE_WORK:-/scratch/project_465003383/unlearning_baselines}" study="${1:-}" apply=0
  [ "${2:-}" = apply ] && apply=1
  [ -n "$study" ] || { echo "hpo_salvage <study, e.g. hpo-ce-u-wmarea> [apply]"; return 1; }
  [ -f internal/uwiki/hpo/summarize_trial.py ] || { echo "run from the repo root"; return 1; }
  local queued; queued=$(squeue -u "$USER" -h -o %j) || { echo "squeue failed"; return 1; }
  local obj=wm cap=5.0; case "$study" in *-wmarea) obj=wmarea; cap=75.8;; esac
  local cell tag m steps scored unscored s n=0 got=0 tot=0
  printf '%-28s %-8s %-26s %-26s %s\n' trial trained "scored rungs" "unscored checkpoints" disk
  for cell in "$W/hpo/$study"-t*/*/*/; do
    [ -d "$cell" ] || continue
    [ -f "${cell}hpo_result.json" ] && continue
    tag=$(basename "$(dirname "$(dirname "$cell")")"); m=$(basename "$(dirname "$cell")")
    grep -qxF "$tag" <<< "$queued" && continue
    steps=$(tail -1 "${cell}metrics.jsonl" 2>/dev/null | grep -o '"optimizer_step": *[0-9]*' | grep -o '[0-9]*$')
    scored=""; unscored=""
    for s in 1 2 3 5 8 13 21 34 55; do
      if [ -f "${cell}evals/step-$s/gaussian_watermark.done" ]; then scored="$scored $s"
      elif [ -d "${cell}step-$s" ]; then unscored="$unscored $s"; fi
    done
    n=$((n+1)); tot=$((tot + $(du -sk "$cell" 2>/dev/null | cut -f1)))
    printf '%-28s %-8s %-26s %-26s %s\n' "$tag" "${steps:-none}" "${scored:- none}" "${unscored:- none}" "$(du -sh "$cell" 2>/dev/null | cut -f1)"
    if [ "$apply" = 1 ] && [ -n "$scored" ]; then
      ( source internal/lumi/env.sh > /dev/null 2>&1 || exit 1
        TRIAL=$((10#${tag##*-t})) METHOD="$m" CELL_DIR="${cell%/}" RUNGS="1 2 3 5 8 13 21 34 55" \
        ANCHOR_ROOT="$W/hpo/anchors-f3" IL_EXPERIMENT=knowledge-acquisition UTIL_CAP_PCT="$cap" HPO_OBJECTIVE="$obj" \
          python internal/uwiki/hpo/summarize_trial.py --out "${cell}hpo_result.json" ) > /dev/null 2>&1 \
        && got=$((got+1)) || echo "    could not summarize $tag"
    fi
  done
  echo "$n trial(s) without a result, $((tot / 1024 / 1024)) GB on disk$([ "$apply" = 1 ] && echo "; summarized $got")"
}
