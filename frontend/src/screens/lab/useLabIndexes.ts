// The lab's index queries and mutations. The list polls while an index builds.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  activateLabIndex,
  createLabIndex,
  deleteLabIndex,
  listLabIndexes,
  retireLabIndex,
} from "@/api/client";
import { queryKeys } from "@/api/queryKeys";
import type { ChunkerName, ContextualizerName, LabIndex, NewIndexRequest } from "@/api/types";
import { useToast } from "@/components/toast/ToastProvider";

import { POLL_MS } from "./indexes";

export function useLabIndexes() {
  return useQuery({
    queryKey: queryKeys.lab.indexes(),
    queryFn: listLabIndexes,
    refetchInterval: (query) =>
      query.state.data?.some((index) => index.status === "building") ? POLL_MS : false,
  });
}

/** Activate, retire, delete, create and rebuild, each with a toast; each refreshes the lab. */
export function useIndexActions() {
  const queryClient = useQueryClient();
  const { toast } = useToast();

  const refresh = () =>
    Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.lab.all() }),
      // The shell's active-index pill and the jobs list.
      queryClient.invalidateQueries({ queryKey: queryKeys.health() }),
      queryClient.invalidateQueries({ queryKey: queryKeys.jobs.all() }),
    ]);

  const activate = useMutation({
    mutationFn: (index: LabIndex) => activateLabIndex(index.id),
    onSuccess: (_result, index) => toast({ title: "Index active", description: index.name }),
    onSettled: refresh,
  });
  const retire = useMutation({
    mutationFn: (index: LabIndex) => retireLabIndex(index.id),
    onSuccess: (_result, index) => toast({ title: "Index retired", description: index.name }),
    onSettled: refresh,
  });
  const remove = useMutation({
    mutationFn: (index: LabIndex) => deleteLabIndex(index.id),
    onSuccess: (_result, index) => toast({ title: "Index deleted", description: index.name }),
    onSettled: refresh,
  });
  const create = useMutation({
    mutationFn: (body: NewIndexRequest) => createLabIndex(body),
    onSuccess: (index) => toast({ title: "Building index", description: index.name }),
    onSettled: refresh,
  });

  // The same spec again: the server queues a new build of a failed index. The listed index
  // names its chunker and contextualizer as the server stored them; the server checks them.
  const rebuild = useMutation({
    mutationFn: (index: LabIndex) =>
      createLabIndex({
        chunker: index.chunker as ChunkerName,
        chunker_params: index.chunker_params,
        contextualizer: index.contextualizer as ContextualizerName,
        contextualizer_params: index.contextualizer_params,
        name: index.name,
      }),
    onSuccess: (index) => toast({ title: "Rebuilding index", description: index.name }),
    onSettled: refresh,
  });

  return { activate, retire, remove, create, rebuild };
}
