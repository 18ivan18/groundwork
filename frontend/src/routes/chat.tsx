import { createRoute, type SearchSchemaInput } from "@tanstack/react-router";

import { ChatPage } from "@/screens/chat/ChatPage";

import { rootRoute } from "./root";

export const chatRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/chat",
  /** `conversation`: the one to open first, as a ticket's "Open conversation" link sends. */
  validateSearch: (raw: { conversation?: unknown } & SearchSchemaInput): { conversation?: string } =>
    typeof raw.conversation === "string" ? { conversation: raw.conversation } : {},
  component: ChatPage,
});
