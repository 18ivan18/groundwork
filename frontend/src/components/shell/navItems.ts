import {
  AlignLeft,
  ChartLine,
  Clock,
  Columns2,
  FileText,
  Layers,
  Library,
  MessageSquare,
  Settings,
  Tag,
  Ticket,
  Waypoints,
  ChartNoAxesColumn,
  type LucideIcon,
} from "lucide-react";

import type { LinkProps } from "@tanstack/react-router";

export interface NavItem {
  label: string;
  to: NonNullable<LinkProps["to"]>;
  icon: LucideIcon;
}

export interface NavSection {
  /** A heading over the section, such as "Lab". */
  heading?: string;
  /** Shown only to members of the `admin` group. */
  adminOnly?: boolean;
  items: NavItem[];
}

/** The main navigation, as in docs/design/00-index.html. Settings sits apart at the bottom. */
export const NAV_SECTIONS: NavSection[] = [
  {
    items: [
      { label: "Chat", to: "/chat", icon: MessageSquare },
      { label: "Library", to: "/library", icon: Library },
      { label: "Jobs", to: "/jobs", icon: Clock },
      { label: "Tickets", to: "/tickets", icon: Ticket },
    ],
  },
  {
    heading: "Lab",
    adminOnly: true,
    items: [
      { label: "Indexes", to: "/lab/indexes", icon: Layers },
      { label: "Compare", to: "/lab/compare", icon: Columns2 },
      { label: "Chunk viewer", to: "/lab/chunks", icon: AlignLeft },
      { label: "Evaluations", to: "/lab/evals", icon: ChartNoAxesColumn },
      { label: "Labelling", to: "/lab/labelling", icon: Tag },
      { label: "Prompts", to: "/lab/prompts", icon: FileText },
    ],
  },
  {
    heading: "Admin",
    adminOnly: true,
    items: [
      { label: "Metrics", to: "/admin/metrics", icon: ChartLine },
      { label: "Why this answer", to: "/admin/trace", icon: Waypoints },
    ],
  },
];

export const SETTINGS_ITEM: NavItem = { label: "Settings", to: "/settings", icon: Settings };
