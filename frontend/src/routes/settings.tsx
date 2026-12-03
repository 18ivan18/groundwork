import { createRoute } from "@tanstack/react-router";

import { ScreenPlaceholder } from "@/components/ScreenPlaceholder";

import { rootRoute } from "./root";

export const settingsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/settings",
  component: () => (
    <ScreenPlaceholder
      title="Settings"
      milestone="M12"
      description="Groups, memories, MCP token and usage limits."
    />
  ),
});
