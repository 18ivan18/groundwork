import { useQuery } from "@tanstack/react-query";
import { getRouteApi, Link } from "@tanstack/react-router";
import { ChartNoAxesColumn } from "lucide-react";
import type { ReactNode } from "react";

import { getEvalRun, listEvalRuns } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { EvalResult, EvalRun } from "@/api/types";
import { PageHeader } from "@/components/PageHeader";
import { CARD, EmptyState, ErrorBanner, LoadingLines, TableSkeleton } from "@/components/states";

import { labelText, outcomeText, scoreText, typeText } from "./evals";
import { BADGE_ERROR, BADGE_NEUTRAL, CHIP, TD, TH } from "./styles";

const route = getRouteApi("/lab/evals");
const NUM = `${TD} text-right font-mono tabular-nums whitespace-nowrap`;

function RunsTable({ runs, selected }: { runs: EvalRun[]; selected: string }) {
  return (
    <div className={`${CARD} overflow-x-auto`}>
      <table className="w-full border-collapse text-[13.5px]">
        <thead>
          <tr>
            <th className={TH}>Run</th>
            <th className={TH}>Index</th>
            <th className={TH}>Prompt</th>
            <th className={TH}>Model</th>
            <th className={`${TH} text-right`}>Asked</th>
            <th className={`${TH} text-right`}>Right</th>
            <th className={`${TH} text-right`}>Faithful</th>
            <th className={`${TH} text-right`}>Cost</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr key={run.run} className={`group ${run.run === selected ? "bg-chip" : ""}`}>
              <td className={TD}>
                <Link
                  to="/lab/evals"
                  search={{ run: run.run }}
                  className="font-mono text-xs font-semibold text-primary underline-offset-2 hover:underline"
                  aria-current={run.run === selected ? "true" : undefined}
                >
                  {run.run}
                </Link>
              </td>
              <td className={TD}>{run.index ?? "not recorded"}</td>
              <td className={TD}>{run.prompt_version}</td>
              <td className={`${TD} font-mono text-xs`}>{run.model}</td>
              <td className={NUM}>
                {run.asked}/{run.questions}
              </td>
              <td className={NUM}>{run.correct}</td>
              <td className={NUM}>
                {run.faithfulness === null && run.judged_claims > 0 ? (
                  <Link
                    to="/lab/labelling"
                    className="font-sans text-xs text-primary underline-offset-2 hover:underline"
                  >
                    needs labels
                  </Link>
                ) : (
                  scoreText(run.faithfulness)
                )}
              </td>
              <td className={NUM}>{run.cost_usd === null ? "—" : `$${run.cost_usd.toFixed(4)}`}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function GroupsTable({ run }: { run: EvalRun }) {
  return (
    <div className={`${CARD} overflow-x-auto`}>
      <table className="w-full border-collapse text-[13.5px]">
        <thead>
          <tr>
            <th className={TH}>Collection</th>
            <th className={TH}>Type</th>
            <th className={`${TH} text-right`}>Right</th>
            <th className={`${TH} text-right`}>Refused</th>
            <th className={`${TH} text-right`} title="Share of the evidence given to the model">
              Context recall
            </th>
            <th className={`${TH} text-right`} title="How early that evidence comes">
              Context precision
            </th>
          </tr>
        </thead>
        <tbody>
          {run.groups.map((group) => (
            <tr key={`${group.collection}/${group.type}`} className="group">
              <td className={TD}>{group.collection}</td>
              <td className={TD}>{typeText(group.type)}</td>
              <td className={NUM}>
                {group.correct}/{group.questions}
              </td>
              <td className={NUM}>{group.refused}</td>
              <td className={NUM}>{scoreText(group.context_recall)}</td>
              <td className={NUM}>{scoreText(group.context_precision)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function FailureRow({ result }: { result: EvalResult }) {
  return (
    <tr className="group">
      <td className={TD}>
        <details>
          <summary className="cursor-pointer">{result.question}</summary>
          <p className="mt-1.5 max-w-[640px] text-[13px] whitespace-pre-wrap text-secondary-foreground">
            {result.answer || "No answer was given."}
          </p>
          {result.missing_facts.length > 0 && (
            <p className="mt-1 text-xs text-muted-foreground">
              Not stated: <code>{result.missing_facts.join(", ")}</code>
            </p>
          )}
        </details>
      </td>
      <td className={TD}>{typeText(result.type)}</td>
      <td className={TD}>
        <span className={result.correct ? BADGE_NEUTRAL : BADGE_ERROR}>{outcomeText(result)}</span>
      </td>
      <td className={NUM}>{scoreText(result.context_recall)}</td>
      <td className={TD}>
        {result.label ? (
          <span className={CHIP}>{labelText(result.label)}</span>
        ) : result.suggested_failure ? (
          <span className="text-xs text-muted-foreground">
            {labelText(result.suggested_failure)}?{" "}
            <Link
              to="/lab/labelling"
              search={{ tab: "failures" }}
              className="text-primary underline-offset-2 hover:underline"
            >
              Label it
            </Link>
          </span>
        ) : (
          "—"
        )}
      </td>
    </tr>
  );
}

function RunDetail({ name }: { name: string }) {
  const run = useQuery({ queryKey: queryKeys.lab.evalRun(name), queryFn: () => getEvalRun(name) });
  if (run.isPending) return <LoadingLines label="Loading the run" />;
  if (run.isError) return <ErrorBanner error={run.error} onRetry={() => void run.refetch()} />;
  const failures = run.data.results.filter((result) => result.suggested_failure || result.error);
  return (
    <>
      <GroupsTable run={run.data} />
      <section className={`${CARD} overflow-x-auto`} aria-labelledby="failures">
        <h2 id="failures" className="px-3.5 py-3 font-semibold">
          {name} · {failures.length} to look at of {run.data.asked}
        </h2>
        {failures.length > 0 && (
          <table className="w-full border-collapse text-[13.5px]">
            <thead>
              <tr>
                <th className={TH}>Question</th>
                <th className={TH}>Type</th>
                <th className={TH}>Result</th>
                <th className={`${TH} text-right`}>Context recall</th>
                <th className={TH}>Failure label</th>
              </tr>
            </thead>
            <tbody>
              {failures.map((result) => (
                <FailureRow key={result.id} result={result} />
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  );
}

/** Scored answer runs and their failures (docs/design/12-lab-evals.html). */
export function EvalsPage() {
  const search = route.useSearch();
  const runs = useQuery({ queryKey: queryKeys.lab.evals(), queryFn: listEvalRuns });

  let body: ReactNode;
  if (runs.isPending) {
    body = <TableSkeleton columns={8} label="Loading runs" />;
  } else if (runs.isError) {
    body = <ErrorBanner error={runs.error} onRetry={() => void runs.refetch()} />;
  } else if (runs.data.length === 0) {
    body = (
      <EmptyState
        icon={<ChartNoAxesColumn />}
        title="No scored runs"
        description="Run eval/run_answer_eval.py, then eval/run_eval_report.py."
      />
    );
  } else {
    const selected = search.run ?? runs.data[0].run;
    body = (
      <>
        <RunsTable runs={runs.data} selected={selected} />
        <RunDetail key={selected} name={selected} />
      </>
    );
  }
  return (
    <>
      <PageHeader
        title="Evaluations"
        description="Answer runs, scored by eval/run_eval_report.py. The files in eval/ stay the source of truth."
      />
      {body}
    </>
  );
}
