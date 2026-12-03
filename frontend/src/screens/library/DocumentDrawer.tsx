import { getRouteApi } from "@tanstack/react-router";

import { Drawer } from "@/components/overlays";

const route = getRouteApi("/library/$documentId");

/** Placeholder: the document drawer (04-library-drawer.html) is built on top of this in M3b. */
export function DocumentDrawer() {
  const { documentId } = route.useParams();
  const navigate = route.useNavigate();
  return (
    <Drawer
      open
      onOpenChange={(open) => {
        // Back to the library, keeping its filters.
        if (!open) void navigate({ to: "/library", search: (previous) => previous });
      }}
      title="Document"
    >
      <p className="font-mono text-xs text-muted-foreground">{documentId}</p>
    </Drawer>
  );
}
