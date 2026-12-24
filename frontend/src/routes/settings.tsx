import { createRoute } from "@tanstack/react-router";

import { SettingsPage } from "@/screens/settings/SettingsPage";

import { rootRoute } from "./root";

export const settingsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/settings",
  component: SettingsPage,
});
