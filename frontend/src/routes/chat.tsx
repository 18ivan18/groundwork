import { createRoute } from "@tanstack/react-router";

import { ChatPage } from "@/screens/chat/ChatPage";

import { rootRoute } from "./root";

export const chatRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/chat",
  component: ChatPage,
});
