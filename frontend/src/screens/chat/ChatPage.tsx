import { useMutation, useQuery } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { useState } from "react";

import { ApiError, askQuestion, listDocuments } from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import { AnswerView } from "@/components/AnswerView";
import { CompactAskForm, HomeAskForm } from "@/components/AskForm";
import { AnswerSkeleton, AskError } from "@/components/AskStatus";
import { ExampleQuestions } from "@/components/ExampleQuestions";
import { NoEvidenceCard } from "@/components/NoEvidenceCard";
import { ALL_DOCUMENTS, buildScopes, type Scope } from "@/lib/scopes";

/** What was asked, kept apart from the form, whose text can change while an answer is on screen. */
interface Asked {
  question: string;
  scope: Scope;
}

// The scope picker offers the collections of the documents the user can see.
const SCOPE_PARAMS = { limit: 500 };

/** Today's ask screen, unchanged; M5 replaces it with the streaming chat (01-chat.html). */
export function ChatPage() {
  const navigate = useNavigate();
  const documents = useQuery({
    queryKey: queryKeys.documents.list(SCOPE_PARAMS),
    queryFn: () => listDocuments(SCOPE_PARAMS),
  });
  const ask = useMutation({ mutationFn: askQuestion });

  const [question, setQuestion] = useState("");
  const [scopeValue, setScopeValue] = useState(ALL_DOCUMENTS.value);
  const [asked, setAsked] = useState<Asked | null>(null);

  const scopes = buildScopes(documents.data?.items ?? []);
  const scope = scopes.find((candidate) => candidate.value === scopeValue) ?? ALL_DOCUMENTS;

  function submit(text: string, chosen: Scope) {
    const trimmed = text.trim();
    setQuestion(trimmed);
    setAsked({ question: trimmed, scope: chosen });
    ask.mutate({ question: trimmed, filters: chosen.filters });
  }

  function backToForm(text: string) {
    ask.reset();
    setAsked(null);
    setQuestion(text);
  }

  const errorMessage =
    ask.error instanceof ApiError ? ask.error.message : "Something went wrong. Please try again.";

  return (
    <>
      {asked === null ? (
        <div className="mx-auto flex w-full max-w-[760px] flex-col gap-10 pt-7">
          <div className="flex flex-col gap-2">
            <h1 className="text-[30px] leading-[1.2] font-semibold">
              Ask about the indexed filings
            </h1>
            <p className="text-base leading-[1.55] text-muted-foreground">
              Answers are written only from the documents in your library, with numbered citations
              you can open and check.
            </p>
          </div>
          <HomeAskForm
            question={question}
            onQuestionChange={setQuestion}
            onSubmit={() => submit(question, scope)}
            isPending={ask.isPending}
            scopes={scopes}
            scopeValue={scope.value}
            onScopeChange={setScopeValue}
          />
          {(documents.data?.total ?? 0) > 0 && (
            <ExampleQuestions onPick={(example) => submit(example, ALL_DOCUMENTS)} />
          )}
        </div>
      ) : (
        <>
          <CompactAskForm
            question={question}
            onQuestionChange={setQuestion}
            onSubmit={() => submit(question, asked.scope)}
            isPending={ask.isPending}
            onNewQuestion={() => backToForm("")}
          />
          {ask.isPending && <AnswerSkeleton />}
          {ask.isError && (
            <AskError message={errorMessage} onRetry={() => submit(asked.question, asked.scope)} />
          )}
          {ask.data?.insufficient_evidence === true && (
            <NoEvidenceCard
              retrieved={ask.data.retrieved}
              onUpload={() => void navigate({ to: "/library" })}
              onRephrase={() => backToForm(asked.question)}
            />
          )}
          {ask.data?.insufficient_evidence === false && (
            <AnswerView
              // A new answer starts with its details hidden and nothing highlighted.
              key={ask.submittedAt}
              question={asked.question}
              scopeLabel={asked.scope.label}
              response={ask.data}
            />
          )}
        </>
      )}
      <p className="mt-auto text-xs leading-normal text-muted-foreground">
        Answers come only from indexed documents and may be incomplete. Always check the cited
        passages. Not investment advice.
      </p>
    </>
  );
}
