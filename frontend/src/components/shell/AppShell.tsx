import { Link } from "@tanstack/react-router";
import type { ReactNode } from "react";

import { ActiveIndex } from "./ActiveIndex";
import { MainNav } from "./MainNav";
import { UserSwitcher } from "./UserSwitcher";
import { useSlashToSearch } from "./useSlashToSearch";

function Logo() {
  return (
    <svg width="26" height="26" viewBox="0 0 28 28" aria-hidden="true">
      <rect x="1" y="1" width="26" height="26" rx="6" fill="var(--primary)" />
      <path
        d="M7 19h14M9 15h10M11 11h6M13 7h2"
        stroke="#FFFFFF"
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** The header, the navigation and the page (docs/design/00-index.html). */
export function AppShell({ children }: { children: ReactNode }) {
  useSlashToSearch();
  return (
    <div className="flex min-h-screen flex-col">
      <a
        href="#main"
        className="sr-only rounded-md bg-card px-3 py-2 focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50"
      >
        Skip to content
      </a>
      <header className="flex items-center justify-between gap-3 border-b bg-card px-5 py-3">
        <Link
          to="/chat"
          className="flex min-h-9 items-center gap-2.5 text-base font-bold text-foreground no-underline"
        >
          <Logo />
          groundwork
          <span className="text-sm font-normal text-muted-foreground">knowledge assistant</span>
        </Link>
        <div className="flex items-center gap-2.5">
          <ActiveIndex />
          <UserSwitcher />
        </div>
      </header>
      <div className="flex min-h-0 flex-auto">
        <MainNav />
        <main
          id="main"
          tabIndex={-1}
          className="flex min-w-0 flex-auto flex-col gap-5 px-7 pt-6 pb-8 outline-none"
        >
          {children}
        </main>
      </div>
    </div>
  );
}
